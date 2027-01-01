//! Content-based deduplication. Collect candidates before replacing any files.
use super::{DedupeReport, TRACE_TARGET};
use crate::model::download::hash_file_sha256;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

impl DedupeReport {
    pub(super) fn dedupe(&mut self, root: &Path) -> Result<()> {
        for mut paths in collect_regular_files(root)?.into_values() {
            if paths.len() < 2 {
                continue;
            }
            paths.sort();
            self.groups += 1;
            let keep = &paths[0];
            let size = std::fs::metadata(keep).map(|m| m.len()).unwrap_or(0);
            for other in &paths[1..] {
                if same_file(keep, other)? {
                    continue;
                }
                if self.dry_run || replace_duplicate(keep, other)? {
                    self.hardlinked += 1;
                    self.freed_bytes = self.freed_bytes.saturating_add(size);
                }
            }
        }
        Ok(())
    }
}

fn replace_duplicate(keep: &Path, other: &Path) -> Result<bool> {
    // Stage the old copy so a crash leaves either the original or a recoverable file.
    let tmp = other.with_extension(format!("dedupe-tmp.{}", std::process::id()));
    std::fs::rename(other, &tmp)
        .with_context(|| format!("failed to stage {} for hardlink", other.display()))?;
    if let Err(e) = std::fs::hard_link(keep, other) {
        // Best effort: if restoration also fails, the staged copy remains.
        drop(std::fs::rename(&tmp, other));
        tracing::warn!(
            target: TRACE_TARGET,
            keep = %keep.display(),
            other = %other.display(),
            error = %e,
            "hardlink dedupe skipped"
        );
        return Ok(false);
    }
    // The hard link is already live even if the staged copy remains.
    drop(std::fs::remove_file(&tmp));
    Ok(true)
}

fn collect_regular_files(root: &Path) -> Result<HashMap<String, Vec<PathBuf>>> {
    let mut by_hash: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                tracing::warn!(target: TRACE_TARGET, path = %dir.display(), error = %e, "skip unreadable dir");
                continue;
            }
        };
        for entry in rd {
            let entry = entry.with_context(|| format!("read_dir {}", dir.display()))?;
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            // Skip download staging and lock files.
            if name.contains(".partial") || name.ends_with(".lock") || name.starts_with('.') {
                continue;
            }
            let ft = entry
                .file_type()
                .with_context(|| format!("file_type {}", path.display()))?;
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            // Small files rarely reclaim meaningful space; still hash so exact
            // dups of vocab-scale files hardlink when present.
            let digest =
                hash_file_sha256(&path).with_context(|| format!("hash {}", path.display()))?;
            by_hash.entry(digest).or_default().push(path);
        }
    }
    Ok(by_hash)
}

pub(super) fn same_file(a: &Path, b: &Path) -> Result<bool> {
    let _ma = std::fs::metadata(a)?;
    let _mb = std::fs::metadata(b)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(_ma.dev() == _mb.dev() && _ma.ino() == _mb.ino())
    }
    #[cfg(not(unix))]
    {
        // Stable `MetadataExt` on Windows does not expose file index / volume
        // serial (those APIs are still `windows_by_handle`). Treat as "not
        // known to be the same" so the caller still attempts a hardlink.
        Ok(false)
    }
}
