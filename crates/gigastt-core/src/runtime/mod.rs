pub mod error;
pub mod factory;
pub mod mock;
pub mod ort;
pub mod session;
pub mod tensor;

#[cfg(feature = "candle")]
pub mod candle;

#[cfg(any(feature = "ane", speaker_coreml))]
pub mod coreml;
#[cfg(speaker_coreml)]
pub(crate) use coreml::speaker::ane_package;

/// Returns a Candle factory (Metal on Apple Silicon, CPU otherwise).
#[cfg(feature = "candle")]
pub fn candle_factory() -> Box<dyn RuntimeFactory> {
    Box::new(candle::factory::CandleFactory::new())
}

/// Returns the composite ANE factory (encoder on the Neural Engine, decoder /
/// joiner on ort). macOS-only; off macOS the `ane` feature degrades to the ort
/// path, so this helper is not provided there.
#[cfg(all(feature = "ane", target_os = "macos"))]
pub fn ane_factory() -> Box<dyn RuntimeFactory> {
    Box::new(coreml::factory::AneFactory::new())
}

#[allow(unused_imports, reason = "Runtime re-exports vary by backend")]
pub use error::RuntimeError;
#[allow(unused_imports, reason = "Runtime re-exports vary by backend")]
pub use factory::{Runtime, RuntimeFactory};
#[cfg(feature = "diarization-runtime")]
pub(crate) use ort::factory::speaker_sessions;
#[allow(unused_imports, reason = "Runtime re-exports vary by backend")]
pub use ort::factory::{cpu_factory, production_factory};
pub(crate) use ort::factory::{exact_ort_factory, production_factory_variant_with_cache};
pub use ort::selection::ExecutionProviderChoice;
pub(crate) use ort::selection::{
    auto_backend_name, bind_after_primary_failure, resolve_ort_provider,
};
#[cfg(v4_ort)]
pub(crate) use ort::v4;
#[allow(unused_imports, reason = "Runtime re-exports vary by backend")]
pub use session::RuntimeSession;
#[allow(unused_imports, reason = "Runtime re-exports vary by backend")]
pub use tensor::{ElementType, Shape, Tensor, TensorData, TensorDataView, TensorView};
