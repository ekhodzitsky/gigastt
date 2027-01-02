//! ASR cache paths, validation and atomic publication.
//! Precompiled WeSpeaker exports are read-only and never use this module.
use super::RuntimeError;
use objc2_foundation::NSProcessInfo;
use std::path::{Path, PathBuf};

pub(super) fn compiled_cache_dir(package: &Path) -> PathBuf {
    package
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("compiled_cache")
}

pub(super) fn cached_model_path(package: &Path) -> PathBuf {
    let mut name = package
        .file_stem()
        .unwrap_or("model".as_ref())
        .to_os_string();
    name.push(".mlmodelc");
    compiled_cache_dir(package).join(name)
}

pub(super) fn cached_meta_path(package: &Path) -> PathBuf {
    let mut p = cached_model_path(package).into_os_string();
    p.push(".meta");
    PathBuf::from(p)
}

pub(super) fn macos_product_version() -> String {
    let version = NSProcessInfo::processInfo().operatingSystemVersion();
    let mut product = format!("{}.{}", version.majorVersion, version.minorVersion);
    // A zero patch component is omitted in existing sidecars (e.g. "26.1").
    if version.patchVersion != 0 {
        product.push_str(&format!(".{}", version.patchVersion));
    }
    product
}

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

pub(super) fn current_source_key(package: &Path) -> Result<String, RuntimeError> {
    build_source_key(package, &macos_product_version())
}

pub(super) fn meta_matches(meta_path: &Path, key: &str) -> bool {
    std::fs::read_to_string(meta_path).is_ok_and(|s| s.trim() == key.trim())
}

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
    drop(std::fs::remove_dir_all(path));
}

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
