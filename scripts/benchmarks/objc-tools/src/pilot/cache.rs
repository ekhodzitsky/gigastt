//! Content-identical cache copies and per-arm filesystem identity receipts.
use crate::resolved_path;
use anyhow::{Context, Result, ensure};
use filetime::{FileTime, set_file_times, set_symlink_file_times};
use gigastt_revision_tools::sha;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn descendants(path: &Path, rows: &mut Vec<PathBuf>) -> Result<()> {
    rows.push(path.to_path_buf());
    if fs::symlink_metadata(path)?.is_dir() {
        let mut entries = fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            descendants(&entry.path(), rows)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn identity(metadata: &fs::Metadata) -> Result<Value> {
    use std::os::unix::fs::MetadataExt;
    let nanos = metadata
        .mtime()
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_add(metadata.mtime_nsec()))
        .context("cache mtime overflow")?;
    Ok(json!([metadata.ino(), metadata.size(), nanos]))
}

#[cfg(not(unix))]
fn identity(_: &fs::Metadata) -> Result<Value> {
    anyhow::bail!("cache identity requires Unix")
}

fn content(path: &Path, root: &Path, metadata: &fs::Metadata, name: &str) -> Result<Value> {
    let kind = metadata.file_type();
    if kind.is_symlink() {
        ensure!(
            resolved_path(path, 0)?.starts_with(root),
            "external cache symlink: {name}"
        );
        Ok(json!({"symlink":fs::read_link(path)?}))
    } else if kind.is_file() {
        Ok(json!({"sha256":sha(path)?}))
    } else {
        ensure!(kind.is_dir(), "unsupported cache entry: {name}");
        Ok(json!({"directory":true}))
    }
}

pub fn snapshot(root: &Path) -> Result<Value> {
    ensure!(
        root.is_dir() && !root.is_symlink(),
        "missing compiled cache: {}",
        root.display()
    );
    let root = root.canonicalize()?;
    let mut rows = Vec::new();
    descendants(&root, &mut rows)?;
    let mut values = json!({});
    let mut identities = json!({});
    for path in rows {
        let relative = path.strip_prefix(&root)?;
        let name = if relative.as_os_str().is_empty() {
            "."
        } else {
            relative.to_str().context("non-UTF8 cache path")?
        };
        let metadata = fs::symlink_metadata(&path)?;
        identities[name] = identity(&metadata)?;
        values[name] = content(&path, &root, &metadata, name)?;
    }
    ensure!(
        values
            .as_object()
            .context("cache content")?
            .values()
            .any(|entry| entry.get("sha256").is_some()),
        "empty compiled cache: {}",
        root.display()
    );
    Ok(json!({"content":values,"identity":identities}))
}

#[cfg(unix)]
fn copy_link(source: &Path, target: &Path) -> Result<()> {
    std::os::unix::fs::symlink(fs::read_link(source)?, target)?;
    Ok(())
}

#[cfg(not(unix))]
fn copy_link(_: &Path, _: &Path) -> Result<()> {
    anyhow::bail!("cache symlinks require Unix")
}

fn copy_tree(source: &Path, target: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(source)?;
    let kind = metadata.file_type();
    let atime = FileTime::from_last_access_time(&metadata);
    let mtime = FileTime::from_last_modification_time(&metadata);
    if kind.is_symlink() {
        copy_link(source, target)?;
        set_symlink_file_times(target, atime, mtime)?;
        return Ok(());
    }
    if kind.is_dir() {
        fs::create_dir(target)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy_tree(&entry.path(), &target.join(entry.file_name()))?;
        }
        fs::set_permissions(target, metadata.permissions())?;
    } else {
        ensure!(kind.is_file(), "unsupported cache entry");
        fs::copy(source, target)?;
    }
    set_file_times(target, atime, mtime)?;
    Ok(())
}

pub fn copy_cache(source: &Path, target: &Path) -> Result<()> {
    let expected = snapshot(source)?["content"].clone();
    ensure!(
        !target.exists() && !target.is_symlink(),
        "compiled cache already exists"
    );
    copy_tree(source, target)?;
    ensure!(
        snapshot(target)?["content"] == expected,
        "copied cache differs"
    );
    Ok(())
}
