//! Job queue, workers, and shared helpers (broadcast / sanitize / retry).
#![deny(clippy::let_underscore_must_use)]

use bytes::Bytes;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio_util::sync::CancellationToken;
use tokio_util::task::{TaskTracker, task_tracker::TaskTrackerToken};

use super::super::file_input::ExportParams;
use super::events::JobEvent;
use super::store::{Job, JobStatus, JobStore, JobTransition, TransitionOutcome};

pub trait JobExecution: Send + Sync {
    /// Run one transcription attempt. The executor may update progress via the
    /// store and should return an error for retryable failures.
    fn execute(
        &self,
        id: &str,
        store: Arc<dyn JobStore>,
        body: Bytes,
        params: ExportParams,
    ) -> impl std::future::Future<Output = anyhow::Result<gigastt_core::inference::TranscribeResult>>
    + Send;
}

/// In-memory FIFO job queue. Spawns `concurrency` workers that pull from the
/// store, run the executor, and retry up to `max_retries` on transient failures.
pub struct JobQueue {
    store: Arc<dyn JobStore>,
    creates: TaskTracker,
    workers: AtomicUsize,
    pub(in crate::server) file_zero_context: bool,
    max_retries: u32,
    shutdown: CancellationToken,
}

impl JobQueue {
    /// Create a new queue. `concurrency` is clamped to at least 1.
    pub fn new(
        store: Arc<dyn JobStore>,
        concurrency: usize,
        max_retries: u32,
        shutdown: CancellationToken,
    ) -> Arc<Self> {
        Arc::new(Self::unshared(store, concurrency, max_retries, shutdown))
    }

    pub(crate) fn unshared(
        store: Arc<dyn JobStore>,
        concurrency: usize,
        max_retries: u32,
        shutdown: CancellationToken,
    ) -> Self {
        Self {
            store,
            creates: TaskTracker::new(),
            workers: concurrency.max(1).into(),
            file_zero_context: false,
            max_retries,
            shutdown,
        }
    }

    /// Track in-flight jobs during shutdown. Call once per queue.
    pub fn spawn<E: JobExecution + Clone + 'static>(&self, executor: E, tracker: &TaskTracker) {
        // Reserve each worker once, even if callers race to spawn.
        for _ in 0..self.workers.swap(0, Ordering::Relaxed) {
            let worker = Self {
                store: self.store.clone(),
                creates: self.creates.clone(),
                workers: 0.into(),
                file_zero_context: self.file_zero_context,
                max_retries: self.max_retries,
                shutdown: self.shutdown.clone(),
            };
            tracker.spawn(worker.run(executor.clone()));
        }
    }

    pub(crate) fn is_stopping(&self) -> bool {
        self.shutdown.is_cancelled()
    }

    /// Register before checking shutdown so the drain cannot miss a store write.
    pub(crate) fn begin_create(&self) -> Option<TaskTrackerToken> {
        let guard = self.creates.token();
        (!self.is_stopping()).then_some(guard)
    }

    /// During shutdown, finish admitted writes before draining queued work.
    pub async fn cancel_all_queued(&self) {
        if self.is_stopping() {
            self.creates.close();
            self.creates.wait().await;
        }
        let next = async || match self.store.next_queued().await {
            Err(_) => self.store.next_queued().await.inspect_err(|_| {
                tracing::error!("Failed to dequeue jobs during shutdown");
            }),
            item => item,
        };
        while let Ok(Some(id)) = next().await {
            // The ID is already dequeued. A committed cancellation rejects a replay.
            let cancel = || self.store.transition(&id, JobTransition::Cancel);
            if cancel().await.is_err() && cancel().await.is_err() {
                tracing::error!(job_id = %id, "Could not confirm queued job cancellation");
            }
        }
    }

    async fn run(self, executor: impl JobExecution) {
        while !self.shutdown.is_cancelled() {
            let ready = self.store.on_enqueue();
            let next = self.store.next_queued().await;
            let Ok(Some(id)) = next else {
                tokio::select! {
                    _ = ready, if next.is_ok() => {},
                    _ = self.shutdown.cancelled() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {},
                }
                continue;
            };
            drop(ready);
            let Some(transition) = self.attempt(&id, &executor).await else {
                continue;
            };

            let retry = matches!(transition, JobTransition::Retry);
            if self.store.transition(&id, transition).await.is_err() {
                tracing::error!(job_id = %id, "Failed to persist job outcome");
            }
            // Shutdown may have drained the queue while the store published this retry.
            // Only cancel queued work, never a new attempt already in flight.
            if retry && self.shutdown.is_cancelled() {
                self.cancel_all_queued().await;
            }
        }
    }

    async fn claim(&self, id: &str) -> Result<Option<Job>, JobTransition> {
        use JobTransition::*;
        for _ in 0..2 {
            if self.is_stopping() {
                return Err(Cancel);
            }
            let uncertain = match self.store.transition(id, Start).await {
                Ok(TransitionOutcome::Applied) => false,
                Ok(_) => return Ok(None),
                Err(_) => true,
            };
            // A dequeue is exclusive. Retry Start only if the write did not commit.
            let read = match self.store.get(id).await {
                Err(_) => self.store.get(id).await,
                job => job,
            };
            match read {
                Ok(Some(job)) if job.status == JobStatus::Processing => return Ok(Some(job)),
                Ok(Some(job)) if uncertain && job.status == JobStatus::Queued => continue,
                Ok(_) => return Ok(None),
                Err(_) if uncertain => {
                    tracing::error!(job_id = id, "Could not confirm job claim, cancelling");
                    return Err(Cancel);
                }
                Err(_) => return Err(Fail("Job lookup failed.".into())),
            }
        }
        tracing::error!(job_id = id, "Failed to claim job twice");
        Err(Cancel)
    }

    async fn attempt(&self, id: &str, executor: &impl JobExecution) -> Option<JobTransition> {
        use JobTransition::*;
        let (body, params, attempts) = match self.claim(id).await {
            Ok(Some(job)) => (job.body, job.params, job.attempts),
            Ok(None) => return None,
            Err(outcome) => return Some(outcome),
        };
        if self.is_stopping() {
            return Some(Cancel);
        }
        let result = executor.execute(id, self.store.clone(), body, params).await;
        Some(match result {
            Ok(result) => Complete(result),
            Err(e) if attempts <= self.max_retries && is_retryable_error(&e) => {
                if self.shutdown.is_cancelled() {
                    Cancel
                } else {
                    Retry
                }
            }
            Err(e) => Fail(sanitize_job_error(&e)),
        })
    }
}

/// Report whether the store applied the broadcast, not whether clients read it.
/// Terminal events close the SSE channel after publication.
pub(crate) async fn broadcast_event(store: &dyn JobStore, id: &str, event: JobEvent) -> bool {
    store
        .update(id, Box::new(move |job| job.broadcast(event)))
        .await
        .is_ok()
}

pub(crate) fn is_retryable_error(e: &anyhow::Error) -> bool {
    // A recovered inference panic can succeed on retry. A deterministic timeout
    // would just consume the same worker budget again.
    format!("{e:#}").contains("panicked")
}

pub(crate) fn sanitize_job_error(e: &anyhow::Error) -> String {
    use super::FILE_ZERO_CONTEXT_PARAMS_ERROR as ZERO_CONTEXT;
    use gigastt_core::error::GigasttError::{AudioTooLong, Cancelled, InvalidAudio, InvalidInput};
    // Preserve the REST distinction between a duration limit and corrupt audio.
    match e.downcast_ref() {
        Some(Cancelled) => return "Transcription cancelled.".into(),
        Some(AudioTooLong {
            observed_secs,
            limit_secs,
        }) => {
            return format!(
                "Audio too long: {observed_secs:.0}s exceeds the maximum of {limit_secs:.0}s."
            );
        }
        Some(InvalidInput { message }) if message == ZERO_CONTEXT => return ZERO_CONTEXT.into(),
        Some(InvalidAudio { .. }) => return "Failed to decode audio file. Check format.".into(),
        _ => {}
    }
    let lower = format!("{e:#}").to_ascii_lowercase();
    if lower.contains("inference_timeout") {
        "Inference timed out.".into()
    } else if lower.contains("invalid audio") {
        "Failed to decode audio file. Check format.".into()
    } else {
        "Transcription failed.".into()
    }
}
