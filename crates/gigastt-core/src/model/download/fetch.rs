//! Streaming SHA-256 fetch with atomic rename.

use anyhow::{Context, Result};
use futures_util::StreamExt;
use std::path::Path;
use tokio::io::AsyncWriteExt;

use super::super::hash_reader;
use super::super::progress::{DownloadProgress, ProgressEvent, ProgressSink};
use super::super::variant::{ModelVariant, PREQUANT_RELEASE_BASE};

/// Generate a unique `.partial` path so concurrent processes never write
/// to the same staging file. Uses PID and nanosecond timestamp.
pub(crate) fn partial_path_unique(final_path: &Path) -> std::path::PathBuf {
    let mut path = final_path.as_os_str().to_owned();
    path.push(staging_suffix("partial"));
    path.into()
}

pub(super) fn staging_suffix(kind: &str) -> String {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(".{kind}.{}.{stamp}", std::process::id())
}

/// RAII guard that removes a staged `.partial` file when the download path
/// returns early (stream error, write failure, finalize failure). Armed when
/// the staging path is chosen and disarmed only after the partial has been
/// renamed into its final location, so a flaky network cannot accumulate
/// orphaned `.partial` files.
pub(crate) struct PartialFileGuard(Option<std::path::PathBuf>);

impl PartialFileGuard {
    pub(crate) fn new(path: std::path::PathBuf) -> Self {
        Self(Some(path))
    }

    /// Disarm after the partial was renamed into place: the file no longer
    /// exists at the staging path, so there is nothing left to clean up.
    pub(crate) fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for PartialFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            // Best-effort: a missing file (already cleaned up, or never
            // created because the request failed before staging) is fine,
            // and a removal failure must not mask the original error.
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Compute SHA-256 for a file synchronously, returning the lowercase hex digest.
pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    std::fs::File::open(path)
        .and_then(|file| hash_reader(RetryInterrupted(file)))
        .map(|(_, digest)| digest)
        .with_context(|| format!("Failed to read file for verification: {}", path.display()))
}

// Staged downloads historically used std::fs::read, which retries Interrupted.
// Other readers (including verified packs) must still propagate that error.
struct RetryInterrupted<R>(R);

impl<R: std::io::Read> std::io::Read for RetryInterrupted<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.0.read(buf) {
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                result => return result,
            }
        }
    }
}

/// Verify a staged `.partial` file against `expected_sha256` (when provided)
/// and atomically rename it into `final_path`. On mismatch the partial is
/// removed so a corrupt artefact cannot be mistaken for a good download on
/// restart. On success the partial no longer exists and `final_path` is the
/// only visible artefact. Separated from the network path so the filesystem
/// contract can be unit-tested without a mock HTTP server.
pub(crate) fn finalize_download(
    partial_path: &Path,
    final_path: &Path,
    expected_sha256: Option<&str>,
    label: &str,
) -> Result<()> {
    if let Some(expected) = expected_sha256 {
        let actual = sha256_file(partial_path)?;
        if actual != expected {
            // Remove the corrupt partial so a retry starts clean and so a
            // restart cannot promote the partial to final via race.
            let _ = std::fs::remove_file(partial_path);
            anyhow::bail!("SHA-256 mismatch for {label}: expected {expected}, got {actual}");
        }
        tracing::info!("SHA-256 verified: {label}");
    }

    std::fs::rename(partial_path, final_path).with_context(|| {
        format!(
            "Failed to rename {} -> {}",
            partial_path.display(),
            final_path.display()
        )
    })?;
    Ok(())
}

pub(super) async fn download_hf_files(variant: ModelVariant, dir: &Path) -> Result<()> {
    for file in variant.download_files() {
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{file}",
            variant.hf_repo()
        );
        let final_dest = dir.join(file);
        let expected = variant.checksum(file);
        stream_to_partial_then_finalize(&url, &final_dest, expected, file).await?;
    }
    Ok(())
}

pub(super) async fn download_prequantized_files(variant: ModelVariant, dir: &Path) -> Result<()> {
    for file in variant.prequantized_files() {
        let final_dest = dir.join(file);
        if final_dest.exists() {
            continue;
        }
        let url = format!("{PREQUANT_RELEASE_BASE}/{file}");
        let expected = variant.prequantized_checksum(file);
        stream_to_partial_then_finalize(&url, &final_dest, expected, file).await?;
    }

    Ok(())
}

static OFFLINE_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Disable subsequent model downloads for this process, without changing its
/// environment. Call before starting model acquisition. This setting is
/// one-way: the environment variable cannot override an explicit opt-out.
pub fn enable_offline_mode() {
    OFFLINE_MODE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether air-gapped mode is active: explicit opt-out or `GIGASTT_OFFLINE` set to anything but
/// `""` / `"0"`. In this mode every would-be network fetch fails fast with an
/// instruction naming the missing file instead of a connect timeout.
#[cfg(feature = "net")]
pub fn offline_mode() -> bool {
    OFFLINE_MODE.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var_os("GIGASTT_OFFLINE").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Hard ceiling on a single model-file download. The largest shipped INT8
/// encoder (`ml_ctc_large`) is ~592 MB; 2 GiB leaves room for ANE packages
/// without letting a redirected host fill the disk.
pub(crate) const MAX_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Return an error once `so_far + extra` would exceed [`MAX_DOWNLOAD_BYTES`].
pub(crate) fn reject_if_over_download_cap(so_far: u64, extra: u64) -> Result<()> {
    if so_far.saturating_add(extra) > MAX_DOWNLOAD_BYTES {
        anyhow::bail!(
            "download exceeded size cap of {MAX_DOWNLOAD_BYTES} bytes \
             ({so_far} already written, +{extra})"
        );
    }
    Ok(())
}

/// Streaming download with SHA-256 verification and atomic rename.
///
/// Stages the response into `<final_dest>.partial`, verifies the hash (when
/// `expected_sha256` is provided), and atomically renames the partial into
/// the final path. On checksum mismatch or crash the final path is never
/// observable, so a retry starts from a clean slate.
///
/// Shared by [`ensure_model`] (per-file download loop) and
/// [`ensure_speaker_model`] (single-file diarization download) so the
/// TOCTOU + progress + retry semantics match bit-for-bit.
pub(crate) async fn stream_to_partial_then_finalize(
    url: &str,
    final_dest: &Path,
    expected_sha256: Option<&str>,
    label: &str,
) -> Result<()> {
    Download {
        url,
        final_dest,
        expected_sha256,
        label,
    }
    .run(&ProgressSink::global())
    .await
}

/// One artifact and the transport metadata needed to stage and verify it.
pub(in super::super) struct Download<'a> {
    pub(in super::super) url: &'a str,
    pub(in super::super) final_dest: &'a Path,
    pub(in super::super) expected_sha256: Option<&'a str>,
    pub(in super::super) label: &'a str,
}

impl Download<'_> {
    pub(in super::super) async fn run(&self, sink: &ProgressSink) -> Result<()> {
        // Every network fetch checks offline mode before choosing a staging path.
        let label = self.label;
        if offline_mode() {
            anyhow::bail!(
                "offline mode (GIGASTT_OFFLINE=1): refusing to download {label}; \
                 place the file at {} manually (see docs/deployment.md, \
                 \"Air-gapped / offline installation\")",
                self.final_dest.display()
            );
        }

        let partial = partial_path_unique(self.final_dest);
        let cleanup = PartialFileGuard::new(partial.clone());
        tracing::info!("Downloading {label}...");
        let client = download_client()?;
        let response = client
            .get(self.url)
            .send()
            .await
            .context("HTTP request failed")?;
        let status = response.status();
        if !status.is_success() {
            anyhow::bail!("Download failed for {label}: HTTP {status}");
        }
        self.write_partial(response, &partial, sink).await?;

        if self.expected_sha256.is_some() {
            sink.event(&ProgressEvent::Verify {
                file: label.to_string(),
            });
        }
        finalize_download(&partial, self.final_dest, self.expected_sha256, label)?;
        cleanup.disarm();
        tracing::info!("Saved {label}");
        Ok(())
    }

    async fn write_partial(
        &self,
        response: reqwest::Response,
        partial: &Path,
        sink: &ProgressSink,
    ) -> Result<()> {
        let total_size = response.content_length().unwrap_or(0);
        reject_if_over_download_cap(0, total_size)?;
        let mut progress = DownloadProgress::new(total_size);
        let mut file = tokio::fs::File::create(partial)
            .await
            .context("Failed to create partial model file")?;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("Download stream error")?;
            let size = chunk.len() as u64;
            reject_if_over_download_cap(progress.current, size)?;
            file.write_all(&chunk)
                .await
                .context("Failed to write chunk")?;
            progress.update(size, sink, self.label);
        }
        file.flush().await?;
        drop(file);
        progress.finish(sink, self.label);
        tracing::info!(
            "Wrote partial {} ({} bytes)",
            partial.display(),
            progress.current
        );
        Ok(())
    }
}

/// Bound stalls and redirects while allowing long transfers and HF LFS redirects.
fn download_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(std::time::Duration::from_secs(300))
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .context("Failed to build HTTP client")
}
