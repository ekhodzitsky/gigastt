//! Model-directory cache hygiene: prune stale ORT optimized graphs and
//! optional content-hash hardlink dedupe.
//!
//! ONNX Runtime writes content- and configuration-addressed graphs under
//! `optimized_cache/`. Switching heads or running FP32 leaves zombie graphs
//! that reclaim **hundreds of MiB to ~1 GiB** on polluted installs without
//! changing inference accuracy.

use crate::sha256::{Sha256, hex_lower};
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs::DirEntry;
use std::path::{Path, PathBuf};

use super::ModelVariant;

mod dedupe;

// Keep tracing filters stable for the extracted hardlink helpers.
const TRACE_TARGET: &str = module_path!();

/// Version-scoped subdirectory name for the CoreML compiled-model cache:
/// `ort-<onnxruntime-minor>` (e.g. `ort-27`).
///
/// The CoreML EP compiles each session graph to an `.mlmodelc` bundle under
/// `coreml_cache/`, keyed only by a graph hash — never by the ONNX Runtime build
/// that produced it. A bundle compiled by one ONNX Runtime is not guaranteed
/// loadable by another; loading a stale one makes the CoreML EP fail at
/// prediction time and silently fall back to CPU on every run. Scoping the cache
/// under the ORT minor version means an ORT upgrade simply misses the old entries
/// and recompiles once, which is correct and self-healing.
pub(crate) fn coreml_cache_version_dir() -> String {
    format!("ort-{}", ort::MINOR_VERSION)
}

/// Directory the CoreML EP writes its compiled cache into for a model living in
/// `model_dir`: `model_dir/coreml_cache/ort-<minor>/`. Single source of truth for
/// both the write path (the `ort` runtime factory) and the GC keep-name
/// ([`prune_coreml_cache`]). Only the `coreml` build writes the cache, so the
/// path builder is compiled there; the GC keep-name uses
/// [`coreml_cache_version_dir`] directly and stays available on every build.
#[cfg(feature = "coreml")]
pub(crate) fn coreml_cache_dir(model_dir: &Path) -> PathBuf {
    model_dir
        .join("coreml_cache")
        .join(coreml_cache_version_dir())
}

/// Legacy basename used before content-addressed caching. Kept for source
/// compatibility; new runtime loads never read or write this filename.
pub fn optimized_cache_basename(encoder_path: &Path) -> Option<String> {
    encoder_path
        .file_stem()
        .map(|s| format!("{}_optimized.ort", s.to_string_lossy()))
}

/// Hash a self-contained ONNX source. External tensors require a `location`
/// entry in TensorProto.external_data; conservatively reject any occurrence of
/// that marker, including across read boundaries. False positives only disable
/// caching. Hashing the main protobuf alone cannot identify external weights.
pub(crate) fn optimized_source_hash(path: &Path) -> std::io::Result<Option<String>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = [0u8; 64 * 1024 + 7];
    let mut overlap = 0;
    let mut external = false;
    loop {
        let n = file.read(&mut buf[overlap..])?;
        if n == 0 {
            break;
        }
        hash.update(&buf[overlap..overlap + n]);
        let end = overlap + n;
        external |= memchr::memmem::find(&buf[..end], b"location").is_some();
        overlap = end.min(7);
        buf.copy_within(end - overlap..end, 0);
    }
    Ok((!external).then(|| hex_lower(&hash.finalize())))
}

pub(crate) fn optimized_content_basename(source_hash: &str, settings_hash: &str) -> String {
    format!("{source_hash}-{settings_hash}_optimized.ort")
}

/// Preferred encoder path on disk for `variant`: INT8 when present, else FP32
/// (RNN-T). CTC heads are INT8-only.
pub fn preferred_encoder_path(variant: ModelVariant, dir: &Path) -> Option<PathBuf> {
    let int8 = dir.join(variant.encoder_int8_file());
    if int8.exists() {
        return Some(int8);
    }
    let enc = variant.encoder_file();
    if !enc.is_empty() {
        let fp32 = dir.join(enc);
        if fp32.exists() {
            return Some(fp32);
        }
    }
    None
}

/// Result of pruning `model_dir/optimized_cache/`.
#[derive(Debug, Default, Clone)]
pub struct OptimizedCachePruneReport {
    /// Optimized graphs retained for installed contents, across configurations.
    pub kept: Vec<PathBuf>,
    /// Paths removed (or that would be removed under `dry_run`).
    pub removed: Vec<PathBuf>,
    /// Sum of sizes of `removed` entries.
    pub freed_bytes: u64,
    pub dry_run: bool,
}

/// Result of pruning stale CoreML compiled-model caches under
/// `model_dir/coreml_cache/`.
#[derive(Debug, Default, Clone)]
pub struct CoremlCachePruneReport {
    /// Current-ORT-version cache dir retained, if it exists on disk.
    pub kept: Option<PathBuf>,
    /// Stale cache dirs removed (or that would be under `dry_run`): sibling
    /// `ort-*` version dirs and legacy pre-versioning hash dirs.
    pub removed: Vec<PathBuf>,
    /// Sum of sizes of all files under `removed`.
    pub freed_bytes: u64,
    pub dry_run: bool,
}

/// Result of content-hash hardlink dedupe under `model_dir`.
#[derive(Debug, Default, Clone)]
pub struct DedupeReport {
    /// Number of hash groups with 2+ members.
    pub groups: usize,
    /// Number of paths re-linked (or that would be) onto the keep copy.
    pub hardlinked: usize,
    /// Approximate space reclaimed: sum of sizes of redundant members.
    pub freed_bytes: u64,
    pub dry_run: bool,
}

/// Drop optimized graphs that no installed head can load from
/// `model_dir/optimized_cache/`.
///
/// Keeps all configuration variants whose source digest matches an installed
/// preferred encoder (INT8 preferred), including manifest-named encoders.
/// Legacy basename-only graphs and graphs for removed or changed weights are
/// pruned. No encoders means no deletion, preserving partial installations.
/// Sources with possible external tensors cannot use this cache.
///
/// With `dry_run`, reports what would be deleted without removing files.
pub fn prune_optimized_cache(model_dir: &Path, dry_run: bool) -> Result<OptimizedCachePruneReport> {
    prune_optimized_cache_dir(&model_dir.join("optimized_cache"), model_dir, dry_run)
}

/// Like [`prune_optimized_cache`], but prunes an explicit cache directory
/// instead of the default `model_dir/optimized_cache` — for installs where
/// the cache was relocated via `--optimized-cache-dir`. Keep names are still
/// resolved from the installed heads under `model_dir`.
pub fn prune_optimized_cache_dir(
    cache_dir: &Path,
    model_dir: &Path,
    dry_run: bool,
) -> Result<OptimizedCachePruneReport> {
    let mut report = OptimizedCachePruneReport {
        dry_run,
        ..Default::default()
    };
    super::manifest::reject_versioned_pack(model_dir)?;
    if !cache_dir.is_dir() {
        return Ok(report);
    }

    let Some(keep_hashes) = installed_hashes(model_dir)? else {
        return Ok(report);
    };

    for entry in std::fs::read_dir(cache_dir)
        .with_context(|| format!("failed to read optimized_cache at {}", cache_dir.display()))?
    {
        report.prune_entry(
            entry.context("failed to read optimized_cache entry")?,
            &keep_hashes,
        )?;
    }
    if !report.removed.is_empty() {
        tracing::info!(
            dry_run,
            kept = report.kept.len(),
            removed = report.removed.len(),
            freed_mib = report.freed_bytes / (1024 * 1024),
            "optimized_cache prune finished"
        );
    }
    Ok(report)
}

// None protects an incomplete install. Some(empty) means every installed
// encoder has external weights, so none of the cached graphs are reusable.
fn installed_hashes(model_dir: &Path) -> Result<Option<HashSet<String>>> {
    let mut encoders: Vec<PathBuf> = ModelVariant::ALL
        .into_iter()
        .filter_map(|v| preferred_encoder_path(v, model_dir))
        .collect();

    // A manifest install may rename the encoder away from the hardcoded
    // variant basenames; the engine loads that name, so keep its graph too.
    if let Some(manifest) = super::manifest::ConfiguredManifest::load(model_dir)? {
        encoders.push(manifest.preferred_encoder_path(model_dir));
    }

    if encoders.is_empty() {
        tracing::info!(
            "optimized_cache prune: no usable encoder in {}; leaving cache untouched",
            model_dir.display()
        );
        return Ok(None);
    }
    let mut hashes = HashSet::new();
    for path in encoders {
        let digest =
            optimized_source_hash(&path).with_context(|| format!("hash {}", path.display()))?;
        hashes.extend(digest);
    }
    Ok(Some(hashes))
}

fn matches_installed_graph(name: &str, keep_hashes: &HashSet<String>) -> bool {
    let Some((hash, settings)) = name.split_once('-') else {
        return false;
    };
    keep_hashes.contains(hash)
        && settings
            .strip_suffix("_optimized.ort")
            .is_some_and(|digest| {
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
            })
}

impl OptimizedCachePruneReport {
    fn prune_entry(&mut self, entry: DirEntry, keep_hashes: &HashSet<String>) -> Result<()> {
        let path = entry.path();
        if !path.is_file() {
            return Ok(());
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Only touch ORT optimized graphs (current `.ort` and legacy
        // `.onnx`); leave unrelated files alone.
        if !name.ends_with("_optimized.ort") && !name.ends_with("_optimized.onnx") {
            return Ok(());
        }
        if matches_installed_graph(&name, keep_hashes) {
            self.kept.push(path);
            return Ok(());
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if !self.dry_run {
            std::fs::remove_file(&path).with_context(|| {
                format!("failed to remove stale optimized graph {}", path.display())
            })?;
        }
        self.removed.push(path);
        self.freed_bytes = self.freed_bytes.saturating_add(len);
        Ok(())
    }
}

/// Remove CoreML compiled-model caches produced by a different ONNX Runtime
/// build under `model_dir/coreml_cache/`.
///
/// Keeps only the current version dir (`ort-<minor>/`, see
/// `coreml_cache_dir`); removes every other subdirectory — sibling `ort-*`
/// dirs from other ORT versions and legacy hash dirs written directly under
/// `coreml_cache/` before the cache was version-scoped. Stray files are left
/// alone (mirrors [`prune_optimized_cache`]). Not feature-gated: a CPU build may
/// still need to reclaim a `coreml_cache/` left behind by an earlier CoreML
/// build.
///
/// With `dry_run`, reports what would be deleted without removing anything.
pub fn prune_coreml_cache(model_dir: &Path, dry_run: bool) -> Result<CoremlCachePruneReport> {
    let mut report = CoremlCachePruneReport {
        dry_run,
        ..Default::default()
    };
    super::manifest::reject_versioned_pack(model_dir)?;
    let cache_root = model_dir.join("coreml_cache");
    if !cache_root.is_dir() {
        return Ok(report);
    }

    let keep_name = coreml_cache_version_dir();
    for entry in std::fs::read_dir(&cache_root)
        .with_context(|| format!("failed to read coreml_cache at {}", cache_root.display()))?
    {
        report.prune_entry(
            entry.context("failed to read coreml_cache entry")?,
            &keep_name,
        )?;
    }

    if !report.removed.is_empty() {
        tracing::info!(
            dry_run,
            kept = report.kept.is_some(),
            removed = report.removed.len(),
            freed_mib = report.freed_bytes / (1024 * 1024),
            "coreml_cache prune finished"
        );
    }
    Ok(report)
}

impl CoremlCachePruneReport {
    fn prune_entry(&mut self, entry: DirEntry, keep_name: &str) -> Result<()> {
        let path = entry.path();
        // Only compiled-model cache subdirectories are ours to manage.
        if !path.is_dir() {
            return Ok(());
        }
        if entry.file_name().to_string_lossy() == keep_name {
            self.kept = Some(path);
            return Ok(());
        }
        let size = dir_size_bytes(&path);
        if !self.dry_run {
            std::fs::remove_dir_all(&path).with_context(|| {
                format!("failed to remove stale coreml cache {}", path.display())
            })?;
        }
        self.removed.push(path);
        self.freed_bytes = self.freed_bytes.saturating_add(size);
        Ok(())
    }
}

/// Recursively sum the sizes of regular files under `path`. Best-effort:
/// unreadable entries contribute zero rather than aborting the walk.
fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            match entry.file_type() {
                Ok(ft) if ft.is_dir() => stack.push(entry.path()),
                Ok(ft) if ft.is_file() => {
                    total = total.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
                }
                _ => {}
            }
        }
    }
    total
}

/// Hardlink exact duplicate files under `model_dir` (content SHA-256).
///
/// For each hash group with more than one path, keeps the first path in
/// stable sort order and replaces other members with hardlinks to it. Skips
/// `.partial*` staging files and directories. Cross-device hardlink failures
/// leave the original file in place and are reported via `tracing::warn`.
///
/// With `dry_run`, only measures reclaimable bytes.
pub fn dedupe_model_dir(model_dir: &Path, dry_run: bool) -> Result<DedupeReport> {
    let mut report = DedupeReport {
        dry_run,
        ..Default::default()
    };
    if !model_dir.is_dir() {
        return Ok(report);
    }
    super::manifest::reject_versioned_pack(model_dir)?;

    report.dedupe(model_dir)?;
    if report.hardlinked > 0 {
        tracing::info!(
            dry_run,
            groups = report.groups,
            hardlinked = report.hardlinked,
            freed_mib = report.freed_bytes / (1024 * 1024),
            "model-dir content-hash dedupe finished"
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests;
