//! Resolve model and provider choices, then load the verified session pools.
use super::*;
use crate::runtime::Runtime;

mod pools;
pub(crate) use pools::{LoadOptions, LoadedParts};

impl Engine {
    /// Load ONNX models with `DEFAULT_POOL_SIZE` concurrent session triplets.
    /// Auto-detection checks the manifest first, then encoder filenames with
    /// `rnnt` taking precedence over `e2e_rnnt`. Supply the matching decoder,
    /// joiner and vocabulary for RNN-T models.
    ///
    /// # Errors
    ///
    /// Returns [`GigasttError::ModelLoad`] if model files are missing or ONNX session creation fails.
    pub fn load(model_dir: &str) -> Result<Self, GigasttError> {
        Self::load_with_pool_size(model_dir, DEFAULT_POOL_SIZE)
    }

    /// Load ONNX models with a custom pool size. Requires the *full* pool to
    /// load (every triplet); use [`Engine::load_with_pool_size_min`] to boot on
    /// a partial pool.
    pub fn load_with_pool_size(model_dir: &str, pool_size: usize) -> Result<Self, GigasttError> {
        Self::load_with_pool_size_min(model_dir, pool_size, pool_size)
    }

    /// Load up to `pool_size` triplets. Clamp `min_size` to `1..=pool_size`.
    /// Fail below that minimum; warn and keep a smaller pool otherwise.
    pub fn load_with_pool_size_min(
        model_dir: &str,
        pool_size: usize,
        min_size: usize,
    ) -> Result<Self, GigasttError> {
        // No batch/stream split: the whole pool is interactive.
        Self::load_with_pools(model_dir, pool_size, min_size, 0)
    }

    /// Reserve `batch_pool_size` triplets for REST file transcription and
    /// leave at least one for interactive WebSocket and SSE requests. Zero
    /// shares the interactive pool. Partial loading follows
    /// [`Engine::load_with_pool_size_min`].
    pub fn load_with_pools(
        model_dir: &str,
        pool_size: usize,
        min_size: usize,
        batch_pool_size: usize,
    ) -> Result<Self, GigasttError> {
        Self::load_with_pools_threads(model_dir, pool_size, min_size, batch_pool_size, 1)
    }

    /// Like [`Engine::load_with_pools`], with CPU encoder intra-op threads.
    /// Defaults to one. Higher counts can speed up long recordings; a clamp
    /// prevents `pool_size * threads` from oversubscribing logical CPUs.
    /// CoreML and CUDA use accelerator scheduling.
    pub fn load_with_pools_threads(
        model_dir: &str,
        pool_size: usize,
        min_size: usize,
        batch_pool_size: usize,
        encoder_intra_threads: usize,
    ) -> Result<Self, GigasttError> {
        Self::load_with_pools_threads_variant(
            model_dir,
            None,
            pool_size,
            min_size,
            batch_pool_size,
            encoder_intra_threads,
        )
    }

    /// Like [`Engine::load_with_pools_threads`], with an optional explicit
    /// recognition head (`--model-variant`). Missing files for the selected
    /// head fail with `ModelLoad`; `None` keeps automatic selection.
    pub fn load_with_pools_threads_variant(
        model_dir: &str,
        variant: Option<ModelVariant>,
        pool_size: usize,
        min_size: usize,
        batch_pool_size: usize,
        encoder_intra_threads: usize,
    ) -> Result<Self, GigasttError> {
        Self::load_with_pools_threads_variant_cache(
            model_dir,
            variant,
            pool_size,
            min_size,
            batch_pool_size,
            encoder_intra_threads,
            None,
        )
    }

    /// Like [`Engine::load_with_pools_threads_variant`], with an optional ORT
    /// CPU graph cache directory. Defaults to `<model_dir>/optimized_cache`;
    /// choose a writable directory for read-only model installs.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_pools_threads_variant_cache(
        model_dir: &str,
        variant: Option<ModelVariant>,
        pool_size: usize,
        min_size: usize,
        batch_pool_size: usize,
        encoder_intra_threads: usize,
        optimized_cache_dir: Option<PathBuf>,
    ) -> Result<Self, GigasttError> {
        Self::load_with_execution_provider(
            model_dir,
            variant,
            pool_size,
            min_size,
            batch_pool_size,
            encoder_intra_threads,
            optimized_cache_dir,
            crate::runtime::ExecutionProviderChoice::Auto,
        )
    }

    /// Like [`Engine::load_with_pools_threads_variant_cache`], with an explicit
    /// execution provider. `Auto` may fall back to CPU. An exact provider fails
    /// the load when it is not compiled in, or when a CoreML warmup would
    /// otherwise rebuild the pool on CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_execution_provider(
        model_dir: &str,
        variant: Option<ModelVariant>,
        pool_size: usize,
        min_size: usize,
        batch_pool_size: usize,
        encoder_intra_threads: usize,
        optimized_cache_dir: Option<PathBuf>,
        execution_provider: crate::runtime::ExecutionProviderChoice,
    ) -> Result<Self, GigasttError> {
        let dir = Path::new(model_dir);
        // Size the pool for the selected head before creating the runtime.
        let variant = resolve_variant_required(variant, dir)?;
        let (pool_size, encoder_intra_threads) =
            resource_limits(dir, variant, pool_size, encoder_intra_threads);
        let allow_cpu_fallback =
            crate::runtime::bind_after_primary_failure(execution_provider).is_ok();
        let (factory, execution_provider) =
            provider_factory(model_dir, variant, optimized_cache_dir, execution_provider)?;
        let options = LoadOptions {
            pool_size,
            min_size,
            batch_pool_size,
            encoder_intra_threads,
            allow_cpu_fallback,
            execution_provider,
        };
        Self::load_with_factory(dir, Some(variant), factory, options)
    }
}

fn resource_limits(
    dir: &Path,
    variant: ModelVariant,
    requested: usize,
    threads: usize,
) -> (usize, usize) {
    // A pooled triplet can deserialize a separate encoder. Bound idle memory
    // before clamping encoder threads to avoid oversubscribing logical CPUs.
    let bytes = std::fs::metadata(encoder_model_path(dir, variant))
        .map(|m| m.len())
        .unwrap_or(0);
    let size = sizing::cap_pool_size_for_ram(requested, bytes, sizing::effective_ram_bytes());
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    (
        size,
        sizing::clamp_encoder_intra_threads(size, threads, cpus),
    )
}

fn provider_factory(
    model_dir: &str,
    variant: ModelVariant,
    cache: Option<PathBuf>,
    provider: crate::runtime::ExecutionProviderChoice,
) -> Result<(Box<dyn RuntimeFactory>, &'static str), GigasttError> {
    let dir = Path::new(model_dir);
    if provider == crate::runtime::ExecutionProviderChoice::Auto {
        return Ok((
            production_factory_variant_with_cache(dir, Some(variant), cache),
            crate::runtime::auto_backend_name(variant),
        ));
    }
    let bound = crate::runtime::resolve_ort_provider(provider).map_err(|error| {
        GigasttError::ModelLoad {
            path: model_dir.to_string(),
            source: Some(error.into()),
        }
    })?;
    Ok((
        crate::runtime::exact_ort_factory(bound, dir, cache),
        bound.as_str(),
    ))
}

struct SessionLoader<'a> {
    dir: &'a Path,
    variant: ModelVariant,
    factory: &'a dyn RuntimeFactory,
    options: LoadOptions,
    files: ResolvedModelFiles,
}

impl Engine {
    /// Load through the selected factory, including caller-injected test runtimes.
    pub(crate) fn load_with_factory(
        dir: &Path,
        variant: Option<ModelVariant>,
        factory: Box<dyn RuntimeFactory>,
        mut options: LoadOptions,
    ) -> Result<Self, GigasttError> {
        // A present manifest is validated even with an explicit head.
        let variant = resolve_variant_required(variant, dir)?;
        options.pool_size = options.pool_size.max(1);
        options.min_size = options.min_size.clamp(1, options.pool_size);

        let runtime = factory.create(options.encoder_intra_threads)?;
        let mut files =
            ResolvedModelFiles::resolve(dir, variant).map_err(|e| load_error(dir, e))?;
        if factory.verify_on_disk_checksums() {
            files.verify_pinned_checksums(variant)?;
        }
        let loader = SessionLoader {
            dir,
            variant,
            factory: factory.as_ref(),
            options,
            files,
        };
        let engine = loader.build(runtime.as_ref())?;
        tracing::info!(
            execution_provider = engine.execution_provider(),
            "execution provider bound"
        );
        Ok(engine)
    }
}

fn load_error(dir: &Path, error: anyhow::Error) -> GigasttError {
    GigasttError::ModelLoad {
        path: dir.display().to_string(),
        source: Some(error.into()),
    }
}

impl SessionLoader<'_> {
    fn build(&self, runtime: &dyn Runtime) -> Result<Engine, GigasttError> {
        let pool_size = self.options.pool_size;
        let variant = self.variant;
        tracing::info!("Detected model variant: {variant:?}");
        self.log_backend();
        let (triplets, execution_provider) = self.sessions(runtime)?;
        let tokenizer = Tokenizer::load(&self.files.vocab).map_err(|e| load_error(self.dir, e))?;
        tracing::info!(
            "Models loaded (vocab_size={}, pool_size={pool_size})",
            tokenizer.vocab_size()
        );
        // Probe only. The first diarization request opens the speaker session.
        #[cfg(feature = "diarization")]
        let speaker_encoder = diarization::probe_speaker_encoder(self.dir);
        // Only actual ANE sessions use the fixed-shape 30s chunk window.
        let ane_encoder = triplets.first().is_some_and(|t| t.encoder.is_ane_encoder());
        let (pool, batch_pool) = Engine::split_pool(triplets, self.options.batch_pool_size);
        let engine = Engine::from_loaded_parts(LoadedParts {
            pool,
            batch_pool,
            tokenizer,
            variant,
            int8: self.options.execution_provider != "candle" && self.files.using_int8,
            ane_encoder,
            execution_provider,
            #[cfg(feature = "diarization")]
            speaker_encoder,
        });
        #[cfg(feature = "coreml")]
        let engine = self.probe(engine)?;
        Ok(engine)
    }

    fn log_backend(&self) {
        let pool_size = self.options.pool_size;
        // Candle uses FP32 safetensors even when the pack contains an INT8 encoder.
        if self.options.execution_provider == "candle" {
            tracing::info!(
                "Loading Candle models from {} (pool_size={pool_size})...",
                self.dir.display()
            );
        } else {
            if self.files.using_int8 {
                tracing::info!("Using INT8 quantized encoder");
            } else {
                tracing::info!("Using explicitly configured FP32 encoder");
            }
            tracing::info!(
                "Loading ONNX models from {} (pool_size={pool_size})...",
                self.dir.display()
            );
        }
        #[cfg(feature = "coreml")]
        tracing::info!("Using CoreML execution provider (Neural Engine + CPU)");
        #[cfg(feature = "cuda")]
        tracing::info!("Using CUDA execution provider (falls back to CPU if unavailable)");
        #[cfg(not(any(feature = "coreml", feature = "cuda", feature = "candle")))]
        tracing::info!("Using CPU execution provider");
    }

    fn triplets(&self, runtime: &dyn Runtime) -> anyhow::Result<Vec<SessionTriplet>> {
        load_triplets_runtime(
            runtime,
            &self.files,
            self.variant,
            self.options.pool_size,
            self.options.min_size,
        )
    }

    fn sessions(
        &self,
        runtime: &dyn Runtime,
    ) -> Result<(Vec<SessionTriplet>, &'static str), GigasttError> {
        let model_load = |e| load_error(self.dir, e);
        #[cfg(not(feature = "coreml"))]
        let _ = (self.factory, self.options.allow_cpu_fallback);
        match self.triplets(runtime).map_err(model_load) {
            Ok(triplets) => Ok((triplets, self.options.execution_provider)),
            #[cfg(feature = "coreml")]
            Err(load_err) if self.options.allow_cpu_fallback => {
                tracing::warn!(
                    "CoreML EP failed to load sessions ({load_err:#}); falling back to CPU execution provider"
                );
                let cpu_factory = self.factory.cpu_fallback();
                let cpu = cpu_factory.create(self.options.encoder_intra_threads)?;
                Ok((self.triplets(cpu.as_ref()).map_err(model_load)?, "cpu"))
            }
            Err(error) => Err(error),
        }
    }

    // CoreML compiles lazily. Auto can retry a failed probe on CPU; an exact
    // provider must report the original probe error instead of switching.
    #[cfg(feature = "coreml")]
    fn probe(&self, engine: Engine) -> Result<Engine, GigasttError> {
        if !self.options.allow_cpu_fallback {
            engine.warmup_one()?;
            return Ok(engine);
        }
        sizing::probe_or_rebuild(
            engine,
            |e| e.warmup_one().map_err(anyhow::Error::from),
            |mut e, probe_err| {
                tracing::warn!(
                    "CoreML EP failed at runtime ({probe_err:#}); falling back to CPU execution provider"
                );
                let cpu_factory = self.factory.cpu_fallback();
                let runtime = cpu_factory
                    .create(self.options.encoder_intra_threads)
                    .map_err(|e| anyhow::anyhow!(e))?;
                let triplets = self.triplets(runtime.as_ref())?;
                (e.pool, e.batch_pool) = Engine::split_pool(triplets, self.options.batch_pool_size);
                e.execution_provider = "cpu".to_string();
                Ok(e)
            },
        )
        .map_err(|e| load_error(self.dir, e))
    }
}
