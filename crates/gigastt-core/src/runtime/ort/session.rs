use std::path::Path;
use std::sync::{Arc, Mutex};

use ort::session::{Session, SessionOutputs, builder::SessionBuilder};

use crate::runtime::{
    error::RuntimeError,
    factory::Runtime,
    session::{RuntimeSession, check_output_count},
    tensor::Tensor,
};

use super::{
    cache::{OptimizedCache, StagedGraph},
    factory::{OrtExecutionProvider, OrtFactory},
    tensor::value_to_tensor,
};

/// `ort`-backed runtime that loads sessions for a specific execution provider.
pub struct OrtRuntime {
    environment: ort::environment::Environment,
    intra_threads: usize,
    allow_spinning: bool,
    provider: OrtExecutionProvider,
    secondary_cpu: bool,
    prepacked: Option<Arc<ort::session::builder::PrepackedWeights>>,
    optimized_cache: Option<OptimizedCache>,
}

impl OrtRuntime {
    pub(super) fn new(
        environment: ort::environment::Environment,
        intra_threads: usize,
        factory: &OrtFactory,
    ) -> Self {
        Self {
            environment,
            intra_threads,
            allow_spinning: true,
            provider: factory.provider,
            secondary_cpu: factory.secondary_cpu,
            prepacked: factory.prepacked.clone(),
            optimized_cache: factory.optimized_cache_dir.clone().map(OptimizedCache::new),
        }
    }

    #[cfg(feature = "diarization-runtime")]
    pub(crate) fn without_spinning(mut self) -> Self {
        self.allow_spinning = false;
        self
    }
}

fn load_failed(path: &Path, e: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::LoadFailed {
        path: path.into(),
        message: e.to_string(),
    }
}

impl OrtRuntime {
    /// Assemble the session builder with prepacked weights, execution
    /// providers, and (CPU-only) thread counts. Cheap: no model parsing
    /// happens until `commit_from_file`, so the cache-miss fallback can
    /// simply build a second one.
    fn session_builder(
        &self,
        model_path: &Path,
        is_encoder: bool,
    ) -> Result<SessionBuilder, RuntimeError> {
        let mut builder = Session::builder(&self.environment)
            .map_err(|e| load_failed(model_path, e))?
            .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
            .map_err(|e| load_failed(model_path, e))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| load_failed(model_path, e))?;

        if let Some(prepacked) = self.prepacked.as_ref() {
            builder = builder
                .with_prepacked_weights(prepacked)
                .map_err(|e| load_failed(model_path, e))?;
        }

        let eps = self
            .provider
            .execution_providers(model_path, self.secondary_cpu);
        builder = builder
            .with_execution_providers(&eps)
            .map_err(|e| load_failed(model_path, e))?;

        if self.provider.is_cpu() {
            return self.cpu_threads(builder, model_path, is_encoder);
        }
        Ok(builder)
    }

    fn cpu_threads(
        &self,
        builder: SessionBuilder,
        model_path: &Path,
        is_encoder: bool,
    ) -> Result<SessionBuilder, RuntimeError> {
        let threads = if is_encoder {
            self.intra_threads.max(1)
        } else {
            1
        };
        builder
            .with_intra_op_spinning(self.allow_spinning)
            .map_err(|e| load_failed(model_path, e))?
            .with_inter_op_spinning(self.allow_spinning)
            .map_err(|e| load_failed(model_path, e))?
            .with_intra_threads(threads)
            .map_err(|e| load_failed(model_path, e))?
            .with_inter_threads(1)
            .map_err(|e| load_failed(model_path, e))
    }

    /// A failed read is a cache miss. Never unlink a path another writer
    /// might already have replaced with a complete graph.
    fn try_load_cached_encoder(
        &self,
        model_path: &Path,
        cache: &OptimizedCache,
        hash: &str,
    ) -> Option<Session> {
        let path = cache.existing_path(hash, self.intra_threads, self.prepacked.is_some())?;
        match self.load_mapped_graph(model_path, &path) {
            Ok(session) => {
                tracing::info!(
                    path = %path.display(),
                    "encoder: loaded fresh optimized graph cache, skipped source model"
                );
                Some(session)
            }
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "encoder: optimized graph cache failed to load; falling back to the source model"
                );
                None
            }
        }
    }

    /// Keep the CPU encoder weights in a shared, read-only mapping. Prepacking
    /// on this path duplicated about 145 MiB per session with no measured RTF gain.
    fn load_mapped_graph(
        &self,
        model_path: &Path,
        cache_path: &Path,
    ) -> Result<Session, RuntimeError> {
        self.session_builder(model_path, true)?
            .with_config_entry("session.load_model_format", "ORT")
            .map_err(|e| load_failed(cache_path, e))?
            .with_config_entry("session.use_memory_mapped_ort_model", "1")
            .map_err(|e| load_failed(cache_path, e))?
            .with_config_entry("session.use_ort_model_bytes_for_initializers", "1")
            .map_err(|e| load_failed(cache_path, e))?
            .with_prepacking(false)
            .map_err(|e| load_failed(cache_path, e))?
            .commit_from_file(cache_path)
            .map_err(|e| load_failed(cache_path, e))
    }

    /// Only CPU encoders can have a staged graph. A writable directory does
    /// not guarantee that ORT can write the complete file (e.g. ENOSPC).
    fn load_source(
        &self,
        model_path: &Path,
        mut builder: SessionBuilder,
        staged: Option<&StagedGraph>,
    ) -> Result<Session, RuntimeError> {
        let Some(pending) = staged else {
            return builder
                .commit_from_file(model_path)
                .map_err(|e| load_failed(model_path, e));
        };
        tracing::info!(
            path = %pending.path().display(),
            "encoder: loading source model and refreshing optimized graph cache"
        );
        builder = builder
            .with_optimized_model_path(pending.path())
            .map_err(|e| load_failed(model_path, e))?
            .with_config_entry("session.save_model_format", "ORT")
            .map_err(|e| load_failed(model_path, e))?;
        match builder.commit_from_file(model_path) {
            Ok(session) => {
                pending.publish(model_path);
                Ok(session)
            }
            Err(e) => {
                tracing::warn!(
                    path = %pending.path().display(),
                    error = %e,
                    "encoder: optimized graph cache write failed; retrying without the cache (slower cold start, higher per-session RAM)"
                );
                self.session_builder(model_path, true)?
                    .commit_from_file(model_path)
                    .map_err(|e| load_failed(model_path, e))
            }
        }
    }
}

impl Runtime for OrtRuntime {
    fn load_session(
        &self,
        model_path: &Path,
        is_encoder: bool,
    ) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
        self.load_session_with_model_hash(model_path, is_encoder, None)
    }

    fn load_session_with_model_hash(
        &self,
        model_path: &Path,
        is_encoder: bool,
        source_hash: Option<&str>,
    ) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
        let cache = if is_encoder && self.provider.is_cpu() {
            self.optimized_cache.as_ref()
        } else {
            None
        };
        let source_hash = match cache {
            Some(cache) => cache
                .source_hash(model_path, source_hash)
                .map_err(|e| load_failed(model_path, e))?,
            None => None,
        };
        // Check identity under the same gate as publication. Waiting pool
        // triplets reuse the first writer's graph instead of re-optimizing it.
        let _cache_guard = cache.map(OptimizedCache::lock);
        let entry = cache.zip(source_hash.as_deref());
        if let Some((cache, hash)) = entry
            && let Some(session) = self.try_load_cached_encoder(model_path, cache, hash)
        {
            return Ok(Box::new(OrtSession::from_session(session)));
        }
        let builder = self.session_builder(model_path, is_encoder)?;
        let staged = entry.and_then(|(cache, hash)| {
            cache.stage(hash, self.intra_threads, self.prepacked.is_some())
        });
        let session = self.load_source(model_path, builder, staged.as_ref())?;
        Ok(Box::new(OrtSession::from_session(session)))
    }
}

/// `ort`-backed session wrapping a loaded ONNX model.
pub struct OrtSession {
    session: Mutex<Session>,
}

impl OrtSession {
    pub(super) fn from_session(session: Session) -> Self {
        Self {
            session: Mutex::new(session),
        }
    }

    /// Keep the lock and the borrowed inputs alive until all outputs have been consumed.
    fn with_outputs<T>(
        &self,
        inputs: &[Tensor],
        consume: impl FnOnce(SessionOutputs<'_>) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        let session_inputs: Vec<ort::session::SessionInputValue<'_>> = inputs
            .iter()
            .map(Tensor::as_ort_input)
            .collect::<Result<_, _>>()?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| RuntimeError::InferenceFailed("ort session mutex poisoned".into()))?;
        let outputs = session
            .run(&session_inputs[..])
            .map_err(RuntimeError::inference)?;

        consume(outputs)
    }
}

impl RuntimeSession for OrtSession {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        self.with_outputs(inputs, |outputs| {
            outputs
                .into_iter()
                .map(|(_name, value)| value_to_tensor(value))
                .collect()
        })
    }

    fn run_f32_into(
        &self,
        inputs: &[Tensor],
        destinations: &mut [&mut Vec<f32>],
    ) -> Result<(), RuntimeError> {
        self.with_outputs(inputs, |outputs| {
            check_output_count(outputs.len(), destinations.len())?;
            // Validate every borrowed output before changing any caller buffer.
            // ORT values and the session guard stay alive through both passes.
            for (_, output) in outputs.iter() {
                output
                    .try_extract_tensor::<f32>()
                    .map_err(RuntimeError::inference)?;
            }
            for ((_, output), destination) in outputs.iter().zip(destinations) {
                let (_, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(RuntimeError::inference)?;
                destination.clear();
                destination.extend_from_slice(data);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
