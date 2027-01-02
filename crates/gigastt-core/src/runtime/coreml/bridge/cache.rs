//! Compile + disk-cache a per-bucket `.mlpackage` as `.mlmodelc`.

use std::path::Path;

use objc2::rc::Retained;
use objc2_core_ml::{MLComputeUnits, MLModel, MLModelConfiguration};
use objc2_foundation::{NSString, NSURL};

use super::ns_error_message;
use crate::runtime::error::RuntimeError;

#[cfg(any(feature = "ane", test))]
pub(super) use super::disk::*;

pub(super) fn configuration(cpu_and_ne: bool) -> Retained<MLModelConfiguration> {
    // SAFETY: the new configuration is exclusively owned until model creation.
    let config: Retained<MLModelConfiguration> = unsafe { MLModelConfiguration::new() };
    let units = if cpu_and_ne {
        MLComputeUnits::CPUAndNeuralEngine
    } else {
        MLComputeUnits::CPUOnly
    };
    // SAFETY: the live config is still private to this call.
    unsafe { config.setComputeUnits(units) };
    config
}

/// Load a GigaAM bucket from compiled_cache or compile its source package.
#[cfg(any(feature = "ane", test))]
pub(super) fn compile_and_load(
    package: &Path,
    cpu_and_ne: bool,
) -> Result<Retained<MLModel>, RuntimeError> {
    let config = configuration(cpu_and_ne);
    let cached = cached_model_path(package);
    if let Some(model) = try_cached_model(package, &cached, &config) {
        return Ok(model);
    }
    tracing::info!(package = %package.display(), cache = %cached.display(),
        "compiling ANE model (cold-start ~20s), caching for fast restarts");
    let url = compile_package(package)?;
    let stored = url.path().and_then(|path| {
        populate_cache(package, Path::new(&path.to_string()))
            .inspect_err(|e| tracing::warn!(%e, "ANE cache write failed, loading from temp"))
            .ok()?;
        load_model_from_dir(&cached, &config)
            .inspect_err(|e| tracing::warn!(%e, "fresh ANE cache load failed"))
            .ok()
    });
    stored.map_or_else(|| load_model_from_url(package, &url, &config), Ok)
}

#[cfg(any(feature = "ane", test))]
fn try_cached_model(
    package: &Path,
    cached: &Path,
    config: &MLModelConfiguration,
) -> Option<Retained<MLModel>> {
    if !cached.is_dir() {
        return None;
    }
    let key = current_source_key(package)
        .inspect_err(|e| tracing::warn!(error = %e, "could not compute ANE cache key; recompiling"))
        .ok()?;
    if !meta_matches(&cached_meta_path(package), &key) {
        tracing::info!(cache = %cached.display(), "ANE compiled-model cache stale; recompiling");
        return None;
    }
    match load_model_from_dir(cached, config) {
        Ok(model) => {
            tracing::info!(cache = %cached.display(), "loaded compiled ANE model from cache");
            Some(model)
        }
        Err(e) => {
            tracing::warn!(cache = %cached.display(), %e, "cached ANE model failed to load; recompiling");
            None
        }
    }
}

fn model_path(path: &Path, message: &str) -> Result<Retained<NSString>, RuntimeError> {
    let path_str = path.to_str().ok_or_else(|| RuntimeError::LoadFailed {
        path: path.to_path_buf(),
        message: message.to_string(),
    })?;
    Ok(NSString::from_str(path_str))
}

/// Compile synchronously on the blocking, once-per-bucket load path.
#[cfg(any(feature = "ane", test))]
#[allow(
    deprecated,
    reason = "the asynchronous replacement requires a completion handler"
)]
fn compile_package(package: &Path) -> Result<Retained<NSURL>, RuntimeError> {
    let ns_path = model_path(package, "package path is not valid UTF-8")?;
    let pkg_url = NSURL::fileURLWithPath(&ns_path);
    // SAFETY: `compileModelAtURL_error` is a Core ML class method that takes the
    // source-model URL by reference and returns either a Retained<NSURL>
    // pointing at the compiled `.mlmodelc` (which we own) or a Retained<NSError>.
    unsafe { MLModel::compileModelAtURL_error(&pkg_url) }.map_err(|err| RuntimeError::LoadFailed {
        path: package.to_path_buf(),
        message: format!("compileModelAtURL failed: {}", ns_error_message(&err)),
    })
}

/// Load a compiled `.mlmodelc` from a local directory path with `config`.
pub(super) fn load_model_from_dir(
    compiled_dir: &Path,
    config: &MLModelConfiguration,
) -> Result<Retained<MLModel>, RuntimeError> {
    let ns_path = model_path(compiled_dir, "compiled model path is not valid UTF-8")?;
    let url = NSURL::fileURLWithPath(&ns_path);
    load_model_from_url(compiled_dir, &url, config)
}

fn load_model_from_url(
    package: &Path,
    compiled_url: &NSURL,
    config: &MLModelConfiguration,
) -> Result<Retained<MLModel>, RuntimeError> {
    // SAFETY: `modelWithContentsOfURL_configuration_error` loads a compiled
    // model from the URL, using our config; both args are borrowed and the call
    // returns an owned MLModel or an NSError.
    unsafe { MLModel::modelWithContentsOfURL_configuration_error(compiled_url, config) }.map_err(
        |err| RuntimeError::LoadFailed {
            path: package.to_path_buf(),
            message: format!("modelWithContentsOfURL failed: {}", ns_error_message(&err)),
        },
    )
}
