//! Cooperative cancellation and no-progress supervision for transcription tasks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Sets a shared abort flag when dropped. Held in the REST handler's async
/// scope so that a client disconnect — which drops the handler future before it
/// returns — flips the flag, and the detached blocking decode observes it at the
/// next decode step and releases its pooled triplet. On the normal return
/// path the flag is set after the result is already in hand, so it is a no-op.
pub(crate) struct AbortOnDrop(pub Arc<AtomicBool>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Link a blocking SSE producer to shutdown and receiver disconnect. Dropping
/// the returned guard after the producer finishes also retires the watcher.
pub(crate) fn stream_abort<T: Send + 'static>(
    tx: &tokio::sync::mpsc::Sender<T>,
    shutdown: tokio_util::sync::CancellationToken,
    tracker: &tokio_util::task::TaskTracker,
) -> (Arc<AtomicBool>, tokio_util::sync::DropGuard) {
    let abort = Arc::new(AtomicBool::new(false));
    let flag = abort.clone();
    let finished = tokio_util::sync::CancellationToken::new();
    let complete = finished.clone();
    let tx = tx.clone();
    tracker.spawn(async move {
        tokio::select! {
            biased;
            _ = complete.cancelled() => return,
            _ = shutdown.cancelled() => {},
            _ = tx.closed() => {},
        }
        flag.store(true, Ordering::Relaxed);
    });
    (abort, finished.drop_guard())
}

/// Outcome of awaiting a blocking transcription under the no-progress watchdog.
pub(crate) enum WatchdogOutcome<T> {
    /// The blocking task finished; carries the raw join result.
    Joined(Result<T, tokio::task::JoinError>),
    /// No window completed within the inference timeout. `abort` was set so the
    /// run cancels at its next decode step and frees the triplet.
    TimedOut,
}

/// Abort a stalled transcription after `timeout_secs` without progress.
/// Zero disables the timeout. Shutdown still requests cancellation and
/// waits for the task. Progress has no timestamp, so a completed window
/// resets the budget when observed (up to 100 ms later with prompt scheduling).
pub(crate) async fn await_transcription_watchdog<T>(
    mut handle: tokio::task::JoinHandle<T>,
    progress: &AtomicU64,
    abort: &AtomicBool,
    timeout_secs: u64,
    shutdown: &tokio_util::sync::CancellationToken,
) -> WatchdogOutcome<T> {
    let timeout = std::time::Duration::from_secs(timeout_secs);
    let poll_interval = std::time::Duration::from_millis(100);
    let mut last_progress = progress.load(Ordering::Relaxed);
    let mut observed_at = tokio::time::Instant::now();
    let mut shutdown_fired = false;
    loop {
        // Bound the sleep before scheduling it. The full timeout might not fit an Instant.
        let poll = async {
            let remaining = timeout.saturating_sub(observed_at.elapsed());
            tokio::time::sleep(remaining.min(poll_interval)).await;
        };
        tokio::select! {
            joined = &mut handle => return WatchdogOutcome::Joined(joined),
            _ = shutdown.cancelled(), if !shutdown_fired => {
                shutdown_fired = true;
                abort.store(true, Ordering::Relaxed);
            }
            _ = poll, if timeout_secs != 0 => {
                let current = progress.load(Ordering::Relaxed);
                if current > last_progress {
                    last_progress = current;
                    observed_at = tokio::time::Instant::now();
                } else if observed_at.elapsed() >= timeout {
                    abort.store(true, Ordering::Relaxed);
                    return WatchdogOutcome::TimedOut;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
