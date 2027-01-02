//! Native Core ML loading and synchronous prediction. Only this bridge
//! handles the retained Objective-C model and its input/output providers.
use crate::runtime::error::RuntimeError;
use objc2::rc::Retained;
use objc2_core_ml::MLModel;
use parking_lot::Mutex;
use std::path::Path;

mod cache;
#[cfg(any(feature = "ane", test))]
mod disk;
mod predict;
pub use predict::predict_f32;

struct OwnedModel(Retained<MLModel>);

// SAFETY: MLModel permits serialized use across threads, not concurrent calls.
// https://developer.apple.com/documentation/coreml/mlmodel
// The only Rust-owned retain moves into a private mutex. No handle escapes,
// so final release on the last owner’s thread follows all predictions.
unsafe impl Send for OwnedModel {}

pub struct SharedModel(Mutex<OwnedModel>);

#[cfg(any(feature = "ane", test))]
pub fn compile_and_load(package: &Path, cpu_and_ne: bool) -> Result<SharedModel, RuntimeError> {
    let model = cache::compile_and_load(package, cpu_and_ne)?;
    Ok(SharedModel(Mutex::new(OwnedModel(model))))
}

/// Verified speaker packages never enter the ASR compilation cache.
#[cfg(speaker_coreml)]
pub(super) fn load_precompiled(dir: &Path, cpu_and_ne: bool) -> Result<SharedModel, RuntimeError> {
    let model = cache::load_model_from_dir(dir, &cache::configuration(cpu_and_ne))?;
    Ok(SharedModel(Mutex::new(OwnedModel(model))))
}

pub(super) fn ns_error_message(err: &objc2_foundation::NSError) -> String {
    err.localizedDescription().to_string()
}

#[cfg(test)]
mod tests;
