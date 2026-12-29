//! Polling, settling and in-flight file changes for watch-folder transcription.

use super::{
    FileSignature, ProcessCtx, TranscribeFn, WatchOptions, WatchSummary, process_with_retries,
};
use anyhow::Context;
use std::collections::{HashMap, HashSet, hash_map::Entry};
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
    Failed,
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

type Completion = (PathBuf, anyhow::Result<()>);

#[derive(Default)]
struct Watcher {
    known: HashMap<PathBuf, WatchEntry>,
    tasks: JoinSet<Completion>,
    summary: WatchSummary,
}

impl Watcher {
    fn register_backlog(&mut self, ctx: &ProcessCtx) -> anyhow::Result<()> {
        for path in ctx.scan_inputs()? {
            if let Ok(sig) = FileSignature::read(&path) {
                self.known.insert(
                    path,
                    WatchEntry {
                        sig,
                        status: WatchStatus::Done,
                    },
                );
            }
        }
        Ok(())
    }

    fn poll(&mut self, ctx: &Arc<ProcessCtx>, opts: &WatchOptions) -> anyhow::Result<()> {
        let files = ctx.scan_inputs()?;
        let present: HashSet<_> = files.iter().collect();
        self.known
            .retain(|path, entry| entry.status.running() || present.contains(path));

        for path in files {
            let Ok(sig) = FileSignature::read(&path) else {
                continue;
            };
            let entry = match self.known.entry(path.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(WatchEntry {
                        sig,
                        status: WatchStatus::Pending(0),
                    });
                    continue;
                }
                Entry::Occupied(slot) => slot.into_mut(),
            };
            if entry.observe(sig, opts.settle_polls.max(1))
                && self.tasks.len() < opts.batch.concurrency.max(1)
            {
                entry.status = WatchStatus::InFlight;
                self.tasks.spawn(process_with_retries(
                    path,
                    ctx.clone(),
                    opts.batch.retries,
                    Some(sig),
                ));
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
        match result {
            Ok(()) => {
                self.summary.processed += 1;
                entry.status = WatchStatus::Done;
                let processed = self.summary.processed;
                tracing::info!(processed, "done {}", path.display());
            }
            Err(e) => {
                self.summary.failed += 1;
                entry.status = WatchStatus::Failed;
                tracing::warn!(error = %format!("{e:#}"), "failed {}", path.display());
            }
        }
    }
}

/// Watch the input directory for new or changed files. Skip the initial backlog
/// and wait for all in-flight files to finish after a shutdown request.
pub async fn run_watch(
    opts: &WatchOptions,
    transcribe: TranscribeFn,
    shutdown: CancellationToken,
) -> anyhow::Result<WatchSummary> {
    anyhow::ensure!(
        !opts.poll_interval.is_zero(),
        "poll_interval must be positive"
    );
    let ctx = Arc::new(ProcessCtx::prepare(&opts.batch, transcribe)?);
    let mut watcher = Watcher::default();
    watcher.register_backlog(&ctx)?;
    let backlog = watcher.known.len();
    let poll_ms = opts.poll_interval.as_millis() as u64;
    tracing::info!(backlog, poll_ms, "watching {}", ctx.dirs.input.display());
    let mut ticker = tokio::time::interval(opts.poll_interval);
    while !shutdown.is_cancelled() {
        tokio::select! {
            () = shutdown.cancelled() => break,
            _ = ticker.tick() => {
                if let Err(e) = watcher.poll(&ctx, opts) {
                    tracing::warn!(error = %format!("{e:#}"), "scan failed; retrying next poll");
                }
            }
            // An empty JoinSet would wake immediately and starve the ticker.
            Some(joined) = watcher.tasks.join_next(), if !watcher.tasks.is_empty() => {
                watcher.complete(joined.context("watch task panicked")?);
            }
        }
    }
    while let Some(joined) = watcher.tasks.join_next().await {
        watcher.complete(joined.context("watch task panicked")?);
    }
    Ok(watcher.summary)
}

#[cfg(test)]
mod tests;
