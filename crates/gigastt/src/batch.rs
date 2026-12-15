//! Batch and watch-folder transcription helpers for the offline CLI.
//!
//! Model-free by design: the engine is injected as a [`TranscribeFn`] closure,
//! so the traversal / rendering / retry / watch state machine is unit-tested
//! without loading ONNX models.

use anyhow::Context;
use gigastt_core::export::{ExportFormat, RenderOpts};
use gigastt_core::inference::TranscribeResult;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

mod paths;
mod storage;
mod watch;
pub use paths::{
    SUPPORTED_EXTENSIONS, collect_audio_files, is_audio_file, output_path_for, parse_formats,
};
use storage::{Destinations, Directories};
pub use watch::run_watch;

/// Injectable transcription step: maps an audio file path to its result. The
/// production closure checks out a pool triplet and calls
/// `Engine::transcribe_file`; tests stub it out.
pub type TranscribeFn = Arc<dyn Fn(PathBuf) -> anyhow::Result<TranscribeResult> + Send + Sync>;

/// Shared knobs for one batch run.
pub struct BatchOptions {
    /// Root directory scanned (recursively) for audio files.
    pub input_dir: PathBuf,
    /// Directory the rendered outputs are written into (created if absent).
    pub output_dir: PathBuf,
    /// Formats rendered per input file (`{stem}.{ext}` per format).
    pub formats: Vec<ExportFormat>,
    /// Subtitle / Markdown rendering options.
    pub render_opts: RenderOpts,
    /// Optional directory successfully processed sources are moved into.
    pub move_to: Option<PathBuf>,
    /// Delete the source file after successful processing.
    pub delete_source: bool,
    /// Max files transcribed concurrently (bounded by the engine pool).
    pub concurrency: usize,
    /// Extra attempts after the first failure (per file).
    pub retries: u32,
}

/// Outcome counters of a [`run_batch`] run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BatchSummary {
    /// Files transcribed and written successfully.
    pub processed: usize,
    /// Files that failed after all retries.
    pub failed: usize,
    /// Files never started because the run was interrupted.
    pub skipped: usize,
    /// Whether the run was cut short by a shutdown request.
    pub interrupted: bool,
}

/// Outcome counters of a [`run_watch`] session.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WatchSummary {
    /// Files transcribed and written successfully.
    pub processed: usize,
    /// Files that failed after all retries.
    pub failed: usize,
}

/// Watch-specific knobs on top of [`BatchOptions`].
pub struct WatchOptions {
    /// Processing settings shared with one-shot batches.
    pub batch: BatchOptions,
    /// Delay between directory scans.
    pub poll_interval: Duration,
    /// Consecutive identical observations (size + mtime) required before a
    /// file is considered fully written and scheduled.
    pub settle_polls: u32,
}

/// Shared per-run state handed to every processing task.
struct ProcessCtx {
    dirs: Directories,
    formats: Vec<ExportFormat>,
    render_opts: RenderOpts,
    delete_source: bool,
    transcribe: TranscribeFn,
}

impl ProcessCtx {
    fn prepare(opts: &BatchOptions, transcribe: TranscribeFn) -> anyhow::Result<Self> {
        Ok(Self {
            dirs: Directories::prepare(opts)?,
            formats: opts.formats.clone(),
            render_opts: opts.render_opts,
            delete_source: opts.delete_source,
            transcribe,
        })
    }

    fn destinations(&self, source: &Path) -> anyhow::Result<Destinations> {
        Destinations::plan(
            source,
            &self.dirs.output,
            &self.formats,
            self.dirs.archive.as_deref(),
        )
    }

    fn scan_inputs(&self) -> anyhow::Result<Vec<PathBuf>> {
        let mut files = collect_audio_files(&self.dirs.input)?;
        // Sources moved by earlier runs must not be picked up again.
        if let Some(excluded) = &self.dirs.archive {
            files.retain(|p| !p.starts_with(excluded));
        }
        Ok(files)
    }
}

/// One attempt: transcribe, render every format, then apply the post-success
/// source policy (move / delete). Runs on a blocking thread because both the
/// engine call and the file IO are synchronous.
async fn process_one_attempt(
    path: PathBuf,
    ctx: Arc<ProcessCtx>,
    signature: FileSignature,
) -> anyhow::Result<()> {
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        signature.ensure_unchanged(&path)?;
        let destinations = ctx.destinations(&path)?;
        destinations.ensure_unused()?;
        let result = (ctx.transcribe)(path.clone())?;
        signature.ensure_unchanged(&path)?;

        let staged = ctx
            .formats
            .iter()
            .zip(&destinations.reports)
            .map(|(format, destination)| {
                let rendered = format.render(&result, &ctx.render_opts);
                storage::stage_report(destination, &rendered)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // Report any occupied name before publishing. Exclusive publication
        // is still required because another writer can commit after this check.
        destinations.ensure_unused()?;
        signature.ensure_unchanged(&path)?;
        for (file, destination) in staged.into_iter().zip(&destinations.reports) {
            storage::publish(file, destination)?;
        }
        if let Some(destination) = destinations.archive {
            storage::move_file(&path, &destination, signature)?;
        } else if ctx.delete_source {
            storage::remove_source(&path, signature)?;
        }
        Ok(())
    })
    .await
    .context("batch task panicked")?
}

/// Retry wrapper around [`process_one_attempt`]: `retries` extra attempts with
/// a short linear backoff between them.
async fn process_with_retries(
    path: PathBuf,
    ctx: Arc<ProcessCtx>,
    retries: u32,
    settled: Option<FileSignature>,
) -> (PathBuf, anyhow::Result<()>) {
    let signature = match settled.map_or_else(|| FileSignature::read(&path), Ok) {
        Ok(signature) => signature,
        Err(error) => return (path, Err(error)),
    };
    let mut attempt = 0_u32;
    loop {
        match process_one_attempt(path.clone(), ctx.clone(), signature).await {
            Ok(()) => return (path, Ok(())),
            Err(e) => {
                attempt += 1;
                if attempt > retries {
                    return (path, Err(e));
                }
                tracing::warn!(
                    attempt,
                    error = %format!("{e:#}"),
                    "retrying {}",
                    path.display()
                );
                tokio::time::sleep(Duration::from_millis(200 * u64::from(attempt))).await;
            }
        }
    }
}

/// Refuse a conflicting batch before any report or archive is published.
fn check_batch_destinations(files: &[PathBuf], ctx: &ProcessCtx) -> anyhow::Result<()> {
    let mut planned = std::collections::HashMap::new();
    for source in files {
        let destinations = ctx.destinations(source)?;
        for path in destinations.paths() {
            if let Some(other) = planned.insert(path.to_path_buf(), source) {
                anyhow::bail!(
                    "destination {} is shared by {} and {}",
                    path.display(),
                    other.display(),
                    source.display()
                );
            }
            storage::ensure_unused(path)
                .with_context(|| format!("destination conflict for {}", source.display()))?;
        }
    }
    Ok(())
}

impl BatchSummary {
    fn record(&mut self, path: &Path, result: anyhow::Result<()>) {
        match result {
            Ok(()) => {
                self.processed += 1;
                tracing::info!(
                    processed = self.processed,
                    failed = self.failed,
                    "done {}",
                    path.display()
                );
            }
            Err(e) => {
                self.failed += 1;
                tracing::warn!(error = %format!("{e:#}"), "failed {}", path.display());
            }
        }
    }
}

/// Process every supported audio file under `input_dir` once, up to
/// `concurrency` files in flight. On a shutdown request the scheduler stops
/// starting new files and waits for the in-flight ones to finish.
pub async fn run_batch(
    opts: &BatchOptions,
    transcribe: TranscribeFn,
    shutdown: tokio_util::sync::CancellationToken,
) -> anyhow::Result<BatchSummary> {
    let ctx = Arc::new(ProcessCtx::prepare(opts, transcribe)?);
    let files = ctx.scan_inputs()?;
    if files.is_empty() {
        tracing::info!("no audio files found in {}", ctx.dirs.input.display());
        return Ok(BatchSummary::default());
    }
    check_batch_destinations(&files, &ctx)?;
    tracing::info!(
        total = files.len(),
        concurrency = opts.concurrency,
        "starting batch transcription"
    );

    let mut summary = BatchSummary::default();
    let mut set = tokio::task::JoinSet::new();
    let mut iter = files.into_iter();
    let concurrency = opts.concurrency.max(1);
    loop {
        // Cancellation stops new work. Always drain tasks already in flight.
        while !shutdown.is_cancelled() && set.len() < concurrency {
            let Some(path) = iter.next() else { break };
            set.spawn(process_with_retries(path, ctx.clone(), opts.retries, None));
        }
        let Some(joined) = set.join_next().await else {
            break;
        };
        let (path, result) = joined.context("batch task panicked")?;
        summary.record(&path, result);
    }
    summary.skipped = iter.count();
    summary.interrupted = shutdown.is_cancelled();
    Ok(summary)
}

/// A file observation: size and modification time. Identical signatures across
/// `settle_polls` consecutive scans mean the writer is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileSignature {
    len: u64,
    mtime: Option<std::time::SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl FileSignature {
    fn read(path: &Path) -> anyhow::Result<Self> {
        let metadata = std::fs::metadata(path)
            .with_context(|| format!("failed to inspect source {}", path.display()))?;
        Ok(Self {
            len: metadata.len(),
            mtime: metadata.modified().ok(),
            #[cfg(unix)]
            identity: {
                use std::os::unix::fs::MetadataExt;
                (metadata.dev(), metadata.ino())
            },
        })
    }

    fn ensure_unchanged(self, path: &Path) -> anyhow::Result<()> {
        anyhow::ensure!(
            Self::read(path)? == self,
            "source changed while processing {}",
            path.display()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
