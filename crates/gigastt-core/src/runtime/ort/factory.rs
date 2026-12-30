#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use crate::runtime::{
    error::RuntimeError,
    factory::{Runtime, RuntimeFactory},
};

use super::selection::BoundProvider;
use super::session::OrtRuntime;

#[cfg(all(feature = "coreml", feature = "cuda"))]
compile_error!("features `coreml` and `cuda` are mutually exclusive");

/// `ort` execution provider selector.
///
/// As of `ort` 2.0.0-rc.13 the CoreML / CUDA / NNAPI providers live behind
/// `ort`'s own `coreml` / `cuda` / `nnapi` Cargo features, so the variants that
/// name them are compiled in only when our matching feature (which enables the
/// upstream one) is on. A default CPU build carries only `Cpu`. This type is
/// crate-internal (`pub(crate) mod runtime`), so the feature-conditional variant
/// set is not part of the public API.
#[derive(Clone, Copy)]
pub enum OrtExecutionProvider {
    Cpu,
    #[cfg(feature = "coreml")]
    CoreML,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "nnapi")]
    Nnapi,
}

impl OrtExecutionProvider {
    /// Returns the execution-provider list to register when loading a session.
    ///
    /// `model_path` is used to derive provider-specific cache directories (e.g.
    /// CoreML's version-scoped `coreml_cache/ort-<minor>/` next to the model).
    pub(crate) fn execution_providers(
        self,
        model_path: &Path,
        secondary_cpu: bool,
    ) -> Vec<ort::ep::ExecutionProviderDispatch> {
        #[cfg(not(feature = "coreml"))]
        let _ = model_path;
        // Only the CUDA arm consults this. CoreML always keeps a CPU EP for
        // dynamic-shape ops; a CPU-only build has nothing else to register.
        #[cfg(not(feature = "cuda"))]
        let _ = secondary_cpu;
        match self {
            Self::Cpu => vec![ort::ep::CPU::default().build()],
            #[cfg(feature = "coreml")]
            Self::CoreML => vec![coreml_provider(model_path), ort::ep::CPU::default().build()],
            #[cfg(feature = "cuda")]
            Self::Cuda => {
                // `auto` keeps CPU as a second provider so a missing GPU still
                // loads. An exact `cuda` request omits it: session creation
                // fails instead of silently running on CPU.
                let mut eps = vec![ort::ep::CUDA::default().build()];
                if secondary_cpu {
                    eps.push(ort::ep::CPU::default().build());
                }
                eps
            }
            #[cfg(feature = "nnapi")]
            Self::Nnapi => vec![
                ort::ep::NNAPI::default().build(),
                ort::ep::CPU::default().build(),
            ],
        }
    }

    /// Whether this provider is the plain CPU execution provider.
    pub(crate) fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
}

#[cfg(feature = "coreml")]
fn coreml_provider(model_path: &Path) -> ort::ep::ExecutionProviderDispatch {
    use ort::ep::ArbitrarilyConfigurableExecutionProvider;
    // CoreML keys bundles by graph hash. Scope them by ORT version
    // to avoid reusing incompatible bundles after an upgrade.
    let dir = model_path.parent().unwrap_or_else(|| Path::new("."));
    let cache_dir = crate::model::coreml_cache_dir(dir);
    ort::ep::CoreML::default()
        .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
        // ort rc.15 serializes this bool as "true". CoreML requires
        // "1" to keep dynamic time axes out of compiled partitions.
        .with_arbitrary_config("RequireStaticInputShapes", "1")
        .with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine)
        .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction)
        .with_model_cache_dir(cache_dir.to_string_lossy())
        .build()
}

/// Factory that creates an `ort` runtime configured for a specific provider.
pub struct OrtFactory {
    pub(super) provider: OrtExecutionProvider,
    /// Register the CPU EP behind CoreML/CUDA. Exact CUDA turns this off.
    /// CoreML always keeps it: dynamic-shape ops stay on CPU by design.
    pub(super) secondary_cpu: bool,
    pub(super) prepacked: Option<Arc<ort::session::builder::PrepackedWeights>>,
    pub(super) optimized_cache_dir: Option<PathBuf>,
}

impl OrtFactory {
    fn with_provider(provider: OrtExecutionProvider) -> Self {
        Self {
            provider,
            secondary_cpu: true,
            prepacked: None,
            optimized_cache_dir: None,
        }
    }

    /// CUDA with no CPU provider. Session load fails when the GPU is absent.
    #[cfg(feature = "cuda")]
    pub fn cuda_exact() -> Self {
        let mut factory = Self::cuda();
        factory.secondary_cpu = false;
        factory
    }

    pub fn cpu() -> Self {
        Self::with_provider(OrtExecutionProvider::Cpu)
    }

    #[cfg(feature = "coreml")]
    pub fn coreml() -> Self {
        Self::with_provider(OrtExecutionProvider::CoreML)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda() -> Self {
        Self::with_provider(OrtExecutionProvider::Cuda)
    }

    #[cfg(feature = "nnapi")]
    pub fn nnapi() -> Self {
        Self::with_provider(OrtExecutionProvider::Nnapi)
    }

    pub fn with_prepacked_weights(
        mut self,
        prepacked: Arc<ort::session::builder::PrepackedWeights>,
    ) -> Self {
        self.prepacked = Some(prepacked);
        self
    }

    pub fn with_optimized_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.optimized_cache_dir = Some(dir.into());
        self
    }
}

// ort permits environment creation only once per process. Retain the default
// across independent engines and admin reloads; runtimes and sessions clone it.
static ORT_ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

pub(crate) fn shared_environment() -> Result<ort::environment::Environment, RuntimeError> {
    ORT_ENVIRONMENT
        .get_or_init(|| {
            let environment = ort::init()
                .with_name("gigastt")
                .build()
                .map_err(|error| error.to_string())?;
            tracing::info!(runtime_info = ort::info(), "ONNX Runtime initialized");
            Ok(environment)
        })
        .clone()
        .map_err(|message| RuntimeError::LoadFailed {
            path: std::path::PathBuf::new(),
            message: format!("runtime initialization failed: {message}"),
        })
}

impl RuntimeFactory for OrtFactory {
    fn create(&self, intra_threads: usize) -> Result<Box<dyn Runtime>, RuntimeError> {
        let environment = shared_environment()?;
        Ok(Box::new(OrtRuntime::new(environment, intra_threads, self)))
    }

    fn cpu_fallback(&self) -> Box<dyn RuntimeFactory> {
        cpu_factory()
    }
}

/// Returns the default factory for the active compile-time feature flags.
///
/// This entry point cannot identify the loaded head. With Candle or macOS ANE
/// it assumes the plain Rnnt model. Use [`production_factory`] when the model
/// directory is known so other heads are routed to ORT.
pub fn default_factory() -> Box<dyn RuntimeFactory> {
    #[cfg(feature = "candle")]
    {
        crate::runtime::candle_factory()
    }
    #[cfg(all(feature = "ane", target_os = "macos"))]
    {
        crate::runtime::ane_factory()
    }
    // Only this entry point uses NNAPI. Desktop providers take precedence.
    #[cfg(not(any(feature = "candle", all(feature = "ane", target_os = "macos"))))]
    {
        #[cfg(feature = "coreml")]
        {
            Box::new(OrtFactory::coreml())
        }
        #[cfg(all(feature = "cuda", not(feature = "coreml")))]
        {
            Box::new(OrtFactory::cuda())
        }
        #[cfg(all(feature = "nnapi", not(feature = "coreml"), not(feature = "cuda")))]
        {
            Box::new(OrtFactory::nnapi())
        }
        #[cfg(not(any(feature = "coreml", feature = "cuda", feature = "nnapi")))]
        {
            cpu_factory()
        }
    }
}

/// Returns a CPU-only `ort` factory for auxiliary models.
pub fn cpu_factory() -> Box<dyn RuntimeFactory> {
    Box::new(OrtFactory::cpu())
}

/// Speaker pools need threaded CPU inference without idle workers competing
/// with another slot or the recognition encoder between embedding calls.
#[cfg(feature = "diarization")]
pub(crate) fn speaker_runtime(intra_threads: usize) -> Result<Box<dyn Runtime>, RuntimeError> {
    let environment = shared_environment()?;
    Ok(Box::new(
        OrtRuntime::new(environment, intra_threads, &OrtFactory::cpu()).without_spinning(),
    ))
}

/// Returns a production `ort` factory that preserves the provider selection and
/// disk-cache layout used by the engine before the runtime abstraction.
///
/// Public, stable 1-arg form: selects the backend from the variant detected on
/// disk. The engine calls the crate-internal `production_factory_variant_with_cache`
/// instead, passing the head it has already resolved so an explicit
/// `--model-variant` is honored.
pub fn production_factory(model_dir: &Path) -> Box<dyn RuntimeFactory> {
    production_factory_variant(
        model_dir,
        crate::model::ModelVariant::detect_in_dir(model_dir),
    )
}

/// Which runtime backend [`production_factory_variant`] selects for a resolved head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackendKind {
    /// Default `ort` backend (CPU / CoreML EP / CUDA EP, by compile-time feature).
    Ort,
    /// Pure-Rust Candle backend — rnnt-only.
    Candle,
    /// Apple Neural Engine backend — rnnt-only, macOS-only.
    Ane,
}

/// Pure backend selection for [`production_factory_variant`]. The rnnt-only
/// Candle/ANE backends are chosen ONLY for a resolved `Rnnt` head on a build that
/// compiled them in; every other head — and `None` — uses the `ort` backend.
/// Extracted so the `--model-variant` → backend gate (the candle/ane half of the
/// multi-head fix) is unit-testable without model files.
pub(crate) fn select_backend(variant: Option<crate::model::ModelVariant>) -> BackendKind {
    let is_rnnt = variant == Some(crate::model::ModelVariant::Rnnt);
    #[cfg(feature = "candle")]
    if is_rnnt {
        return BackendKind::Candle;
    }
    #[cfg(all(feature = "ane", target_os = "macos"))]
    if is_rnnt {
        return BackendKind::Ane;
    }
    let _ = is_rnnt;
    BackendKind::Ort
}

/// Build the ort factory for an exact provider. CPU keeps the optimized-graph
/// cache. Exact CUDA does not register a CPU provider beside it.
pub(crate) fn exact_ort_factory(
    provider: BoundProvider,
    model_dir: &Path,
    optimized_cache_dir: Option<PathBuf>,
) -> Box<dyn RuntimeFactory> {
    match provider {
        BoundProvider::Cpu => Box::new(cached_cpu_factory(model_dir, optimized_cache_dir)),
        #[cfg(feature = "coreml")]
        BoundProvider::Coreml => Box::new(OrtFactory::coreml()),
        #[cfg(not(feature = "coreml"))]
        BoundProvider::Coreml => unreachable!("coreml is rejected before this factory is built"),
        #[cfg(feature = "cuda")]
        BoundProvider::Cuda => Box::new(OrtFactory::cuda_exact()),
        #[cfg(not(feature = "cuda"))]
        BoundProvider::Cuda => unreachable!("cuda is rejected before this factory is built"),
    }
}

// Each production CPU factory shares one prepacked-weights container across
// its sessions. The provider may still materialize per-session initializers.
fn cached_cpu_factory(model_dir: &Path, optimized_cache_dir: Option<PathBuf>) -> OrtFactory {
    let prepacked = Arc::new(ort::session::builder::PrepackedWeights::new());
    let cache = optimized_cache_dir.unwrap_or_else(|| model_dir.join("optimized_cache"));
    OrtFactory::cpu()
        .with_optimized_cache_dir(cache)
        .with_prepacked_weights(prepacked)
}

/// Like [`production_factory`], but the caller supplies the resolved recognition
/// head. The rnnt-only candle/ane backends are gated on `variant` directly (see
/// [`select_backend`]) — re-detecting from disk here would reintroduce the
/// multi-head bug where an explicit `--model-variant` override is overruled by
/// `rnnt`-precedence detection. `None` (nothing resolved/detected) selects the ort
/// factory, never the rnnt-only backends — matching the historical
/// `production_factory`.
pub(crate) fn production_factory_variant(
    model_dir: &Path,
    variant: Option<crate::model::ModelVariant>,
) -> Box<dyn RuntimeFactory> {
    production_factory_variant_with_cache(model_dir, variant, None)
}

/// Like [`production_factory_variant`], with an optional override for the CPU
/// encoder's ORT optimized-graph cache directory. `None` keeps the default
/// `<model_dir>/optimized_cache`; `Some(dir)` relocates it (e.g. a writable
/// `CacheDirectory` when the model dir is read-only under systemd
/// `ProtectSystem=strict`).
pub(crate) fn production_factory_variant_with_cache(
    model_dir: &Path,
    variant: Option<crate::model::ModelVariant>,
    optimized_cache_dir: Option<PathBuf>,
) -> Box<dyn RuntimeFactory> {
    // Only the plain Rnnt head is supported by Candle and ANE.
    #[cfg(feature = "candle")]
    if select_backend(variant) == BackendKind::Candle {
        return crate::runtime::candle_factory();
    }
    #[cfg(all(feature = "ane", target_os = "macos"))]
    if select_backend(variant) == BackendKind::Ane {
        return crate::runtime::ane_factory();
    }
    #[cfg(not(any(feature = "candle", all(feature = "ane", target_os = "macos"))))]
    let _ = variant;

    // Automatic CUDA permits CPU fallback. NNAPI is mobile-only and selected
    // through default_factory, never through the server's production path.
    #[cfg(feature = "coreml")]
    let factory = OrtFactory::coreml();
    #[cfg(all(feature = "cuda", not(feature = "coreml")))]
    let factory = OrtFactory::cuda();
    #[cfg(not(any(feature = "coreml", feature = "cuda")))]
    let factory = cached_cpu_factory(model_dir, optimized_cache_dir);
    #[cfg(any(feature = "coreml", feature = "cuda"))]
    let _ = (model_dir, optimized_cache_dir);
    Box::new(factory)
}

#[cfg(test)]
mod tests;
