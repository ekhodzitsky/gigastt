//! Polling, settling and in-flight file changes for watch-folder transcription.

use super::{
    BatchSummary, FileSignature, ProcessCtx, TranscribeFn, WatchOptions, WatchSummary,
    process_with_retries,
};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WatchStatus {
    Pending(u32),
    InFlight,
    /// The file changed before its previous transcription finished.
    Dirty,
    Done,
}

impl WatchStatus {
    fn running(self) -> bool {
        matches!(self, Self::InFlight | Self::Dirty)
    }
}

struct WatchEntry {
    sig: FileSignature,
    status: WatchStatus,
}

impl WatchEntry {
    fn observe(&mut self, sig: FileSignature, settle_polls: u32) -> bool {
        if self.sig != sig {
            self.sig = sig;
            self.status = if self.status.running() {
                WatchStatus::Dirty
            } else {
                WatchStatus::Pending(0)
            };
            return false;
        }
        let WatchStatus::Pending(polls) = &mut self.status else {
            return false;
        };
        *polls = polls.saturating_add(1);
        *polls >= settle_polls
    }
}

type Completion = (PathBuf, Result<()>);

#[derive(Default)]
struct Watcher {
    known: HashMap<PathBuf, WatchEntry>,
    tasks: JoinSet<Completion>,
    summary: BatchSummary,
}

impl WatchOptions {
    /// For move/delete, producers close files outside `.ready` and atomically rename
    /// them into that directory on the same filesystem. Never copy directly into it.
    pub fn validated_input_dir(&self) -> Result<PathBuf> {
        super::paths::validate_formats(&self.batch.formats).map_err(anyhow::Error::msg)?;
        if self.poll_interval.is_zero() {
            anyhow::bail!("poll_interval must be positive");
        }
        let batch = &self.batch;
        if !batch.delete_source && batch.move_to.is_none() {
            return Ok(batch.input_dir.clone());
        }
        let ready = batch.input_dir.join(".ready");
        ensure!(
            ready.symlink_metadata().is_ok_and(|m| m.is_dir()),
            "watch with --delete-source or --move-to requires a real directory at {}. Create it and atomically rename closed files into it",
            ready.display()
        );
        let ready = ready.canonicalize()?;
        if let Some(archive) = &batch.move_to
            && let Ok(path) = archive.canonicalize()
            && ready.starts_with(path)
        {
            anyhow::bail!("--move-to must not equal or contain .ready");
        }
        Ok(ready)
    }
}

impl Watcher {
    fn poll(
        &mut self,
        ctx: &Arc<ProcessCtx>,
        opts: &WatchOptions,
        status: WatchStatus,
    ) -> Result<()> {
        ensure!(!ctx.dirs.input.is_symlink(), "watch root became a symlink");
        let files = ctx.scan_inputs()?;
        let present: HashSet<_> = files.iter().collect();
        self.known
            .retain(|path, entry| entry.status.running() || present.contains(path));

        for path in files {
            let Ok(sig) = FileSignature::read(&path) else {
                continue;
            };
            if (ctx.delete_source || ctx.dirs.archive.is_some()) && path.is_symlink() {
                continue;
            }
            let Some(entry) = self.known.get_mut(&path) else {
                self.known.insert(path, WatchEntry { sig, status });
                continue;
            };
            if entry.observe(sig, opts.settle_polls.max(1))
                && self.tasks.len() < opts.batch.concurrency.max(1)
            {
                entry.status = WatchStatus::InFlight;
                let retries = opts.batch.retries;
                self.tasks
                    .spawn(process_with_retries(path, ctx.clone(), retries, Some(sig)));
            }
        }
        Ok(())
    }

    fn complete(&mut self, (path, result): Completion) {
        let Some(entry) = self.known.get_mut(&path) else {
            return;
        };
        if entry.status == WatchStatus::Dirty {
            // Re-settle the new version without counting the superseded attempt.
            entry.status = WatchStatus::Pending(0);
            return;
        }
        if entry.status != WatchStatus::InFlight {
            return;
        }
        entry.status = WatchStatus::Done;
        self.summary.record(&path, result);
    }
}

/// Skip the initial backlog and drain in-flight work at shutdown. Producers must
/// atomically publish closed files into [`WatchOptions::validated_input_dir`].
pub async fn run_watch(
    opts: &WatchOptions,
    transcribe: TranscribeFn,
    shutdown: CancellationToken,
) -> Result<WatchSummary> {
    let input = opts.validated_input_dir()?;
    let ctx = Arc::new(ProcessCtx::prepare(&opts.batch, &input, transcribe)?);
    let mut watcher = Watcher::default();
    watcher.poll(&ctx, opts, WatchStatus::Done)?;
    tracing::warn!(
        "Atomically rename closed files into the watched directory. Polling cannot detect paused writes."
    );
    let backlog = watcher.known.len();
    if backlog > 0 {
        tracing::warn!("Skipped {backlog} file(s). Once closed, run gigastt transcribe <FILE>.");
    }
    let poll_ms = opts.poll_interval.as_millis() as u64;
    tracing::info!(backlog, poll_ms, "watching {}", ctx.dirs.input.display());
    let mut ticker = tokio::time::interval(opts.poll_interval);
    while !shutdown.is_cancelled() {
        tokio::select! {
            () = shutdown.cancelled() => break,
            _ = ticker.tick() => if let Err(e) = watcher.poll(&ctx, opts, WatchStatus::Pending(0)) {
                tracing::warn!(error = %format!("{e:#}"), "scan failed; retrying next poll");
            },
            // An empty JoinSet would wake immediately and starve the ticker.
            Some(joined) = watcher.tasks.join_next(), if !watcher.tasks.is_empty() =>
                watcher.complete(joined.context("watch task panicked")?),
        }
    }
    while let Some(joined) = watcher.tasks.join_next().await {
        watcher.complete(joined.context("watch task panicked")?);
    }
    let BatchSummary {
        processed, failed, ..
    } = watcher.summary;
    Ok(WatchSummary { processed, failed })
}

#[cfg(test)]
mod tests;
