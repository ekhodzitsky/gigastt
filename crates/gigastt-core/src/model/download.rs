//! Model presence, ensure/download, and the streaming SHA-256 fetch.

use crate::error::GigasttError;
#[cfg(feature = "net")]
use anyhow::Context;
use anyhow::Result;
use std::path::Path;

use super::variant::ModelVariant;
#[cfg(feature = "net")]
use super::variant::PREQUANT_RELEASE_BASE;

/// Stream a file and return its lowercase SHA-256 hex digest.
///
/// Used at engine load (not just download) so a tampered file in
/// `~/.gigastt/models/` cannot be silently mapped.
pub(crate) fn hash_file_sha256(path: &Path) -> std::io::Result<String> {
    let file = std::fs::File::open(path)?;
    super::hash_reader(file).map(|(_, digest)| digest)
}

/// Refuse `path` when its digest is not `expected`.
pub(crate) fn verify_pinned_checksum(path: &Path, expected: &str) -> Result<(), GigasttError> {
    let actual = hash_file_sha256(path).map_err(|e| GigasttError::ModelLoad {
        path: path.display().to_string(),
        source: Some(e.into()),
    })?;
    if actual != expected {
        return Err(GigasttError::ModelLoad {
            path: path.display().to_string(),
            source: Some(format!("SHA-256 mismatch: expected {expected}, got {actual}").into()),
        });
    }
    Ok(())
}

pub(super) fn home_dir() -> Option<std::path::PathBuf> {
    #[cfg(unix)]
    {
        std::env::var_os("HOME").map(std::path::PathBuf::from)
    }
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE").map(std::path::PathBuf::from)
    }
}

/// Return the default model directory path (`~/.gigastt/models/`).
///
/// Falls back to `.gigastt/models` if the home directory cannot be determined.
pub fn default_model_dir() -> String {
    default_path(None)
}

/// Default directory for the optional RuPunct model (`~/.gigastt/models/punct/`).
pub fn default_punct_model_dir() -> String {
    default_path(Some("punct"))
}

/// Default directory for the optional Silero VAD model (`~/.gigastt/models/vad/`).
pub fn default_vad_model_dir() -> String {
    default_path(Some("vad"))
}

fn default_path(sidecar: Option<&str>) -> String {
    let Some(home) = home_dir() else {
        return match sidecar {
            Some(name) => format!(".gigastt/models/{name}"),
            None => ".gigastt/models".into(),
        };
    };
    let mut path = home.join(".gigastt").join("models");
    if let Some(name) = sidecar {
        path.push(name);
    }
    path.to_string_lossy().into_owned()
}

/// Acquire an advisory exclusive lock on a file inside `dir` so that only
/// one process downloads models at a time. The lock is released when the
/// returned file is dropped.
#[cfg(unix)]
#[cfg(feature = "net")]
pub(super) fn acquire_download_lock(dir: &Path) -> Result<std::fs::File> {
    let lock_path = dir.join(".download.lock");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&lock_path)
        .context("Failed to create download lock file")?;
    file.lock().context("Failed to acquire download lock")?;
    Ok(file)
}

/// Decision returned by [`resolve_variant`].
#[derive(Debug, PartialEq, Eq)]
pub enum VariantAction {
    /// Use the variant already present on disk — no download needed.
    Use(ModelVariant),
    /// Download (or re-download) the specified variant.
    Download(ModelVariant),
}

/// Pure decision function: given an optional user-requested variant and the
/// variant already fully present on disk, return what `ensure_model` should do.
///
/// Precedence rules:
/// - **Explicit request + matching install** → `Use` (no-op).
/// - **Explicit request + different/no install** → `Download` the requested variant.
/// - **No request + existing install** → `Use` that install (never clobber it).
/// - **No request + empty dir** → `Download` the default (`Rnnt`).
pub fn resolve_variant(
    requested: Option<ModelVariant>,
    existing: Option<ModelVariant>,
) -> VariantAction {
    match (requested, existing) {
        (Some(req), Some(ex)) if req == ex => VariantAction::Use(req),
        (Some(req), _) => VariantAction::Download(req),
        (None, Some(ex)) => VariantAction::Use(ex),
        (None, None) => VariantAction::Download(ModelVariant::default()),
    }
}

/// Ensure a model is present in `model_dir`, auto-detecting the installed
/// variant and downloading the default (`Rnnt`) only when the directory holds
/// no usable model. Equivalent to `ensure_model_variant(None, model_dir)` with
/// the resolved variant discarded. Preserves the pre-variant public signature.
#[cfg(feature = "net")]
pub async fn ensure_model(model_dir: &str) -> Result<()> {
    ensure_model_variant(None, model_dir).await?;
    Ok(())
}

/// Ensure an appropriate model variant's files exist in `model_dir`,
/// downloading if missing (GitHub Releases for default `rnnt` / `e2e_rnnt`
/// INT8; HuggingFace for CTC heads).
///
/// When `requested` is `Some(v)`, the function enforces that variant `v` is
/// present, downloading it if it isn't (or if the dir holds a different variant).
///
/// When `requested` is `None`, the function respects whatever is already
/// installed: if any variant's complete **prequantized INT8 set** is in
/// `model_dir`, it is used as-is and **no network request is made**. Only when
/// the directory holds no usable INT8 model does it fall back to downloading
/// the default (`Rnnt`) **pre-quantized INT8** set. FP32-only installs are
/// ignored (not considered usable).
///
/// A present `manifest.toml` selects a local custom INT8 pack. Its declared
/// files must exist and its architecture must match an explicit request.
/// Invalid or incomplete custom packs are errors, never download fallbacks.
/// File integrity is still verified by the engine for pinned model basenames.
///
/// Returns the variant that is now ready in `model_dir`.
#[cfg(feature = "net")]
pub async fn ensure_model_variant(
    requested: Option<ModelVariant>,
    model_dir: &str,
) -> Result<ModelVariant> {
    let dir = Path::new(model_dir);

    if let Some(variant) = custom_variant(dir, requested)? {
        tracing::info!("Using custom {variant:?} model pack at {model_dir}");
        return Ok(variant);
    }

    let existing = installed_variant(dir);
    let variant = match resolve_variant(requested, existing) {
        VariantAction::Use(v) => {
            tracing::info!("Using existing {v:?} model at {model_dir}");
            return Ok(v);
        }
        VariantAction::Download(v) => v,
    };

    if let Some(other) = existing
        && other != variant
    {
        tracing::warn!(
            "Model directory {model_dir} holds {other:?} files but {variant:?} was \
             requested; downloading the {variant:?} set (variants are never mixed)"
        );
    }

    let _lock = prepare_download(dir)?;
    // Another process may have finished the download while we waited.
    if is_usable_present(variant, dir) {
        tracing::info!("Model ({variant:?}) found at {model_dir} after lock acquisition");
        return Ok(variant);
    }

    download_builtin(variant, dir).await?;
    tracing::info!("Model download complete");
    Ok(variant)
}

#[cfg(feature = "net")]
fn installed_variant(dir: &Path) -> Option<ModelVariant> {
    // Detection only finds the encoder. Require the entire INT8 set.
    ModelVariant::detect_in_dir(dir).filter(|&v| is_usable_present(v, dir))
}

#[cfg(feature = "net")]
async fn download_builtin(variant: ModelVariant, dir: &Path) -> Result<()> {
    if variant.is_ctc() {
        tracing::info!("Model ({variant:?}) not found, downloading from HuggingFace...");
        download_hf_files(variant, dir).await
    } else {
        tracing::info!(
            "Model ({variant:?}) not found, downloading pre-quantized INT8 bundle from {PREQUANT_RELEASE_BASE}..."
        );
        download_prequantized_files(variant, dir).await
    }
}

/// Invalid custom packs must never fall back to a network download.
#[cfg(feature = "net")]
fn custom_variant(dir: &Path, requested: Option<ModelVariant>) -> Result<Option<ModelVariant>> {
    let Some(configured) = super::manifest::ConfiguredManifest::load(dir)? else {
        return Ok(None);
    };
    let manifest = &configured.manifest;
    anyhow::ensure!(
        requested.is_none_or(|variant| variant == manifest.architecture),
        "requested model variant conflicts with manifest architecture '{}'",
        manifest.architecture.as_str()
    );
    let encoder = configured.resolve_encoder(dir)?;
    let files = [
        Some(encoder.path),
        Some(manifest.vocab_path(dir)),
        manifest.decoder_path(dir),
        manifest.joint_path(dir),
    ];
    for path in files.into_iter().flatten() {
        anyhow::ensure!(
            path.is_file(),
            "custom model pack file missing: {}",
            path.display()
        );
    }
    Ok(Some(manifest.architecture))
}

#[cfg(feature = "net")]
fn prepare_download(dir: &Path) -> Result<Option<std::fs::File>> {
    std::fs::create_dir_all(dir).context("Failed to create model directory")?;
    #[cfg(unix)]
    let lock = Some(acquire_download_lock(dir)?);
    #[cfg(not(unix))]
    let lock = None;
    Ok(lock)
}

/// Ensure the **FP32 download set** for `requested` (or the variant already on
/// disk, else default `Rnnt`) exists in `model_dir`, fetching from HuggingFace
/// when missing.
///
/// **Packaging / quantize source only** — the product runtime never loads FP32.
/// Prefer [`ensure_model_variant`] / [`ensure_prequantized_model_variant`] for
/// inference. Does not quantize; callers run [`crate::quantize`] separately.
#[cfg(feature = "net")]
pub async fn ensure_fp32_model_variant(
    requested: Option<ModelVariant>,
    model_dir: &str,
) -> Result<ModelVariant> {
    let dir = Path::new(model_dir);
    super::manifest::reject_versioned_pack(dir)?;
    let existing = ModelVariant::detect_in_dir(dir).filter(|&v| is_model_present(v, dir));
    let variant = match resolve_variant(requested, existing) {
        VariantAction::Use(v) => {
            tracing::info!("Using existing FP32 {v:?} model at {model_dir}");
            return Ok(v);
        }
        VariantAction::Download(v) => v,
    };

    let _lock = prepare_download(dir)?;

    if is_model_present(variant, dir) {
        tracing::info!("FP32 model ({variant:?}) found at {model_dir} after lock");
        return Ok(variant);
    }

    tracing::info!("Downloading FP32 {variant:?} model set from HuggingFace...");
    download_hf_files(variant, dir).await?;
    tracing::info!("FP32 model download complete");
    Ok(variant)
}

/// Ensure the **pre-quantized** INT8 model bundle for `requested` (or the
/// variant already on disk, else the default `Rnnt`) exists in `model_dir`,
/// downloading it from the pinned GitHub Release if missing.
///
/// This is the product download path: INT8 encoder + decoder + joiner + vocab
/// (no FP32, no on-device quantize). Each file is SHA-256-verified and atomically
/// renamed, reusing the same download primitive as [`ensure_model_variant`].
///
/// If the **pre-quantized INT8 set** is already present, it is used as-is.
/// An FP32-only tree is not a builtin INT8 bundle. Explicit manifests are
/// validated separately by `ensure_model_variant`.
#[cfg(feature = "net")]
pub async fn ensure_prequantized_model_variant(
    requested: Option<ModelVariant>,
    model_dir: &str,
) -> Result<ModelVariant> {
    let dir = Path::new(model_dir);
    super::manifest::reject_versioned_pack(dir)?;
    let variant = requested
        .or_else(|| installed_variant(dir))
        .unwrap_or_default();

    if is_prequantized_present(variant, dir) {
        tracing::info!("Using existing {variant:?} INT8 model at {model_dir}");
        return Ok(variant);
    }

    let _lock = prepare_download(dir)?;

    // Re-check after acquiring the lock in case another process finished.
    if is_prequantized_present(variant, dir) {
        tracing::info!("Pre-quantized {variant:?} model found at {model_dir} after lock");
        return Ok(variant);
    }

    tracing::info!("Downloading pre-quantized {variant:?} model from {PREQUANT_RELEASE_BASE}...");

    download_prequantized_files(variant, dir).await?;
    tracing::info!("Pre-quantized model download complete");
    Ok(variant)
}

/// True when every downloaded file for `variant` is present in `dir`.
///
/// Checks the *downloaded* set (FP32 encoder, decoder, joiner, vocab); the
/// locally-generated INT8 encoder is not required for presence.
pub fn is_model_present(variant: ModelVariant, dir: &Path) -> bool {
    variant
        .download_files()
        .iter()
        .all(|f| dir.join(f).exists())
}

/// True when every file in `variant`'s pre-quantized bundle (INT8 encoder,
/// decoder, joiner, vocab) is present in `dir`. The engine runs from this set
/// alone — no FP32 encoder required.
pub fn is_prequantized_present(variant: ModelVariant, dir: &Path) -> bool {
    variant
        .prequantized_files()
        .iter()
        .all(|f| dir.join(f).exists())
}

/// True when a builtin pack for `variant` is present without a download.
///
/// **INT8 only:** the lean pre-quantized set ([`is_prequantized_present`]) or,
/// for CTC heads, the same INT8-on-disk layout as [`is_model_present`] (CTC
/// download files are already INT8). Explicit manifest packs are validated separately.
pub fn is_usable_present(variant: ModelVariant, dir: &Path) -> bool {
    if variant.is_ctc() {
        // CTC download set is the INT8 encoder + vocab (no separate prequant list).
        return is_model_present(variant, dir) || is_prequantized_present(variant, dir);
    }
    is_prequantized_present(variant, dir)
}

/// Append `.partial` to a path; retained for tests that assert the legacy
/// staging name. Production download path uses `partial_path_unique`.
#[cfg(test)]
pub(super) fn partial_path(final_path: &Path) -> std::path::PathBuf {
    let mut s: std::ffi::OsString = final_path.as_os_str().to_owned();
    s.push(".partial");
    std::path::PathBuf::from(s)
}

#[cfg(feature = "net")]
pub(super) mod fetch;
#[cfg(feature = "net")]
use fetch::{download_hf_files, download_prequantized_files};

#[cfg(feature = "ane")]
pub(super) mod ane;
#[cfg(all(feature = "net", feature = "ane"))]
pub use ane::ensure_ane_packages;
#[cfg(feature = "ane")]
pub use ane::{ane_package_complete, ane_package_dir_name, default_ane_model_dir, is_ane_present};

#[cfg(feature = "net")]
mod sidecars;
#[cfg(all(feature = "net", feature = "diarization-runtime"))]
pub use sidecars::ensure_speaker_model;
#[cfg(feature = "net")]
pub use sidecars::{ensure_punct_model, ensure_vad_model};
