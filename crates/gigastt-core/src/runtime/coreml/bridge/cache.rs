//! Compile + disk-cache a per-bucket `.mlpackage` as `.mlmodelc`.

use std::path::{Path, PathBuf};

use objc2::rc::Retained;
use objc2_core_ml::{MLComputeUnits, MLModel, MLModelConfiguration};
use objc2_foundation::{NSString, NSURL};

use super::ns_error_message;
use crate::runtime::error::RuntimeError;

/// Load a compiled model from the package's sibling `compiled_cache`.
///
/// The cache key covers the package's byte count, newest mtime and macOS
/// product version. Compute units are chosen at load time, so both CPU and
/// Neural Engine can use the same compiled artifact.
///
/// Core ML returns a temporary directory. Persisting it avoids repeating a
/// ~20 s compile per bucket at every startup. If persistence or loading the
/// new cache fails, the temporary model is still available to this call.
pub fn compile_and_load(
    package: &Path,
    cpu_and_ne: bool,
) -> Result<Retained<MLModel>, RuntimeError> {
    // SAFETY: `MLModelConfiguration::new` allocates+initializes a fresh config;
    // `setComputeUnits` is a plain setter on that owned object.
    let config: Retained<MLModelConfiguration> = unsafe { MLModelConfiguration::new() };
    let units = if cpu_and_ne {
        MLComputeUnits::CPUAndNeuralEngine
    } else {
        MLComputeUnits::CPUOnly
    };
    // SAFETY: `config` is a live, uniquely-owned MLModelConfiguration.
    unsafe { config.setComputeUnits(units) };

    let cached = cached_model_path(package);
    if let Some(model) = try_cached_model(package, &cached, &config) {
        return Ok(model);
    }

    tracing::info!(
        package = %package.display(),
        cache = %cached.display(),
        "compiling ANE model (cold-start ~20s), caching for fast restarts"
    );
    let compiled_url = compile_package(package)?;
    if let Some(model) = cache_compiled_model(package, &cached, &compiled_url, &config) {
        return Ok(model);
    }
    load_model_from_url(package, &compiled_url, &config)
}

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
        tracing::info!(
            cache = %cached.display(),
            "ANE compiled-model cache stale (source or OS changed); recompiling"
        );
        return None;
    }
    match load_model_from_dir(cached, config) {
        Ok(model) => {
            tracing::info!(cache = %cached.display(), "loaded compiled ANE model from cache");
            Some(model)
        }
        Err(e) => {
            tracing::warn!(
                cache = %cached.display(),
                error = %e,
                "cached ANE model failed to load; recompiling"
            );
            None
        }
    }
}

fn cache_compiled_model(
    package: &Path,
    cached: &Path,
    compiled_url: &NSURL,
    config: &MLModelConfiguration,
) -> Option<Retained<MLModel>> {
    let Some(temp_dir) = url_to_path(compiled_url) else {
        tracing::warn!("compiled ANE model URL is not a local path; cache skipped");
        return None;
    };
    if let Err(e) = populate_cache(package, &temp_dir) {
        tracing::warn!(
            cache = %cached.display(),
            error = %e,
            "failed to populate ANE compiled-model cache; loading from temp"
        );
        return None;
    }
    load_model_from_dir(cached, config)
        .inspect_err(|e| {
            tracing::warn!(
                cache = %cached.display(),
                error = %e,
                "freshly cached ANE model failed to load; loading from temp"
            )
        })
        .ok()
}

fn model_path(path: &Path, message: &str) -> Result<Retained<NSString>, RuntimeError> {
    let path_str = path.to_str().ok_or_else(|| RuntimeError::LoadFailed {
        path: path.to_path_buf(),
        message: message.to_string(),
    })?;
    Ok(NSString::from_str(path_str))
}

/// Compile synchronously on the blocking, once-per-bucket load path.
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
fn load_model_from_dir(
    compiled_dir: &Path,
    config: &MLModelConfiguration,
) -> Result<Retained<MLModel>, RuntimeError> {
    let ns_path = model_path(compiled_dir, "compiled model path is not valid UTF-8")?;
    let url = NSURL::fileURLWithPath(&ns_path);
    load_model_from_url(compiled_dir, &url, config)
}

/// Load a compiled `.mlmodelc` from a URL with `config`. `package` is only used
/// for the error path's reported path.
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

// ---- compiled-model disk cache -------------------------------------------

/// Name of the cache subdirectory holding compiled `.mlmodelc` bundles, a
/// sibling of the source `.mlpackage` files (mirrors ort's `coreml_cache/`).
const COMPILED_CACHE_DIR: &str = "compiled_cache";

/// Directory holding the compiled-model cache for `package`
/// (`<package.parent>/compiled_cache`).
pub(super) fn compiled_cache_dir(package: &Path) -> PathBuf {
    package
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(COMPILED_CACHE_DIR)
}

/// Cached compiled-model path for `package`
/// (`<package.parent>/compiled_cache/<stem>.mlmodelc`).
pub(super) fn cached_model_path(package: &Path) -> PathBuf {
    let stem = package
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("model"));
    let mut name = stem;
    name.push(".mlmodelc");
    compiled_cache_dir(package).join(name)
}

/// Sidecar validity-key path for `package`'s cached model
/// (`<...>/<stem>.mlmodelc.meta`).
pub(super) fn cached_meta_path(package: &Path) -> PathBuf {
    let mut p = cached_model_path(package).into_os_string();
    p.push(".meta");
    PathBuf::from(p)
}

/// macOS product version (e.g. `26.1`), part of the cache key so a Core ML OS
/// update invalidates compiled models. Reads `sw_vers -productVersion`.
fn macos_product_version() -> Result<String, RuntimeError> {
    let out = std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .map_err(|e| RuntimeError::LoadFailed {
            path: PathBuf::from("sw_vers"),
            message: format!("failed to run sw_vers: {e}"),
        })?;
    if !out.status.success() {
        return Err(RuntimeError::LoadFailed {
            path: PathBuf::from("sw_vers"),
            message: format!("sw_vers exited with {}", out.status),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Recursively sum the total byte size and find the newest mtime (as nanoseconds
/// since the UNIX epoch) of every regular file under `root`.
fn dir_size_and_newest_mtime(root: &Path) -> std::io::Result<(u64, u128)> {
    let mut total: u64 = 0;
    let mut newest: u128 = 0;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                let meta = entry.metadata()?;
                total = total.saturating_add(meta.len());
                if let Ok(mtime) = meta.modified()
                    && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
                {
                    newest = newest.max(dur.as_nanos());
                }
            }
        }
    }
    Ok((total, newest))
}

/// The OS version is injectable so tests can simulate an upgrade.
pub(super) fn build_source_key(package: &Path, os_version: &str) -> Result<String, RuntimeError> {
    let (size, mtime) =
        dir_size_and_newest_mtime(package).map_err(|e| RuntimeError::LoadFailed {
            path: package.to_path_buf(),
            message: format!("failed to stat package for cache key: {e}"),
        })?;
    Ok(format!("size={size} mtime_ns={mtime} os={os_version}"))
}

/// Current validity key for `package` using the live macOS version.
pub(super) fn current_source_key(package: &Path) -> Result<String, RuntimeError> {
    build_source_key(package, &macos_product_version()?)
}

/// True when the sidecar at `meta_path` exists and its content equals `key`
/// (trimmed). A missing / unreadable / differing sidecar is a miss.
pub(super) fn meta_matches(meta_path: &Path, key: &str) -> bool {
    match std::fs::read_to_string(meta_path) {
        Ok(content) => content.trim() == key.trim(),
        Err(_) => false,
    }
}

/// Recursively copy directory `src` into `dst` (creating `dst`). Used to copy
/// the temp `.mlmodelc` into the cache staging dir.
pub(super) fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if ft.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Stage alongside the destination and publish the validity key last.
/// A failed copy never exposes an incomplete model to readers.
pub(super) fn populate_cache(package: &Path, temp_dir: &Path) -> std::io::Result<()> {
    let cache_dir = compiled_cache_dir(package);
    std::fs::create_dir_all(&cache_dir)?;
    sweep_stale_temp_dirs(&cache_dir);

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let staging = cache_dir.join(format!(".staging.{pid}.{stamp}"));
    let trash = cache_dir.join(format!(".trash.{pid}.{stamp}"));
    copy_dir_recursive(temp_dir, &staging).inspect_err(|_| discard(&staging))?;
    publish_model(&staging, &cached_model_path(package), &trash)?;
    let key = current_source_key(package).map_err(std::io::Error::other)?;
    std::fs::write(cached_meta_path(package), key)
}

/// Rename a stale model aside so readers can keep using their open files.
/// Even if the second rename fails, the stale model is never restored.
fn publish_model(staging: &Path, destination: &Path, trash: &Path) -> std::io::Result<()> {
    let stale = destination.exists();
    if stale {
        std::fs::rename(destination, trash).inspect_err(|_| discard(staging))?;
    }
    let result = std::fs::rename(staging, destination).inspect_err(|_| discard(staging));
    if stale {
        discard(trash);
    }
    result
}

// Leftovers are harmless and the next sweep retries cleanup.
fn discard(path: &Path) {
    let _ = std::fs::remove_dir_all(path);
}

/// Best-effort removal of leftover `.staging.*` / `.trash.*` dirs in `cache_dir`
/// from a prior crashed/torn `populate_cache` run. Never fails the caller.
fn sweep_stale_temp_dirs(cache_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(".staging.") || name.starts_with(".trash.") {
            discard(&entry.path());
        }
    }
}

/// Convert a `file://` `NSURL` to a local filesystem path, or `None` if it is
/// not a file URL with a usable path.
fn url_to_path(url: &NSURL) -> Option<PathBuf> {
    // `path` is a safe getter in this objc2-foundation version; it returns an
    // optional owned NSString (the file-system path of a `file://` URL).
    let ns = url.path()?;
    Some(PathBuf::from(ns.to_string()))
}
