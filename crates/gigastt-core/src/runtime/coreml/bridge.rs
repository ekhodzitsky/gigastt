//! Native Core ML loading and synchronous prediction. Only this bridge
//! handles the retained Objective-C model and its input/output providers.
use crate::runtime::error::RuntimeError;
use objc2::rc::Retained;
use objc2_core_ml::MLModel;
use std::path::Path;

mod cache;
mod predict;
pub use predict::predict_f32;

pub type SharedModel = Retained<MLModel>;

pub fn compile_and_load(package: &Path, cpu_and_ne: bool) -> Result<SharedModel, RuntimeError> {
    cache::compile_and_load(package, cpu_and_ne)
}

pub(super) fn ns_error_message(err: &objc2_foundation::NSError) -> String {
    err.localizedDescription().to_string()
}

#[cfg(test)]
mod tests;
