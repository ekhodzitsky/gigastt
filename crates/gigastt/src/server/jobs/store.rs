//! Job persistence contract, status views and in-memory FIFO storage.

mod job;
#[cfg(test)]
mod tests;

use parking_lot::Mutex;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use super::super::config::RuntimeLimits;
use super::events::JobEventSender;
#[cfg(test)]
pub(crate) use job::MAX_JOB_EVENT_SUBSCRIBERS;
pub use job::{Job, JobStatus, JobTransition, TransitionOutcome};

/// Object-safe boxed future returned by [`JobStore`] methods.
pub type JobStoreFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Public status response for `GET /v1/jobs/{id}`.
#[derive(Debug, Clone, Serialize)]
pub struct JobStatusResponse {
    pub job_id: String,
    pub status: JobStatus,
    pub processed_seconds: f64,
    pub percent: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Last provisional text, retained after cancellation or failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial: Option<gigastt_core::inference::TranscriptSegment>,
}

/// Build a public status view from a stored job.
pub(crate) fn job_status_response(job: &Job) -> JobStatusResponse {
    // Decoded duration can differ slightly from the estimate after resampling.
    let percent = match job.status {
        JobStatus::Done => 100,
        _ if job.total_seconds > 0.0 => {
            (((job.processed_seconds / job.total_seconds) * 100.0) as u32).min(100)
        }
        _ => 0,
    };
    JobStatusResponse {
        job_id: job.id.clone(),
        status: job.status,
        processed_seconds: job.processed_seconds,
        percent,
        error: job.error.clone(),
        partial: job.partial.as_ref().and_then(|partial| partial.get()),
    }
}

/// Atomic admission rejected the upload because the queue is full.
#[derive(Debug)]
pub struct JobStoreFull;

impl std::fmt::Display for JobStoreFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("job store is full")
    }
}
impl std::error::Error for JobStoreFull {}

/// Persistence boundary for jobs. Handlers talk to this trait; the in-memory
/// implementation is the default, but a SQLite-backed store can be dropped in.
pub trait JobStore: Send + Sync + 'static {
    /// Register immediately, before the first poll or queue check. Defaults to polling.
    fn on_enqueue(&self) -> JobStoreFuture<'_, ()> {
        Box::pin(std::future::pending())
    }
    /// Persist a new job and return its id.
    fn create<'a>(&'a self, job: Job) -> JobStoreFuture<'a, anyhow::Result<String>>;
    /// Return a clone of the job, if it exists.
    fn get<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<Option<Job>>>;
    /// Read status metadata without requiring a completed transcript. The default
    /// preserves existing stores; implementations can avoid cloning the result.
    fn status<'a>(
        &'a self,
        id: &str,
    ) -> JobStoreFuture<'a, anyhow::Result<Option<JobStatusResponse>>> {
        let id = id.to_owned();
        Box::pin(async move { Ok(self.get(&id).await?.as_ref().map(job_status_response)) })
    }
    /// Register a live listener or send the terminal event under one lock.
    /// Construct subscriptions with [`super::job_event_channel`] and publish
    /// through [`JobEventSender::publish`] to preserve the terminal slot.
    /// Returns false if the job does not exist.
    fn subscribe<'a>(
        &'a self,
        id: &str,
        tx: JobEventSender,
    ) -> JobStoreFuture<'a, anyhow::Result<bool>> {
        let id = id.to_owned();
        Box::pin(async move {
            if self.get(&id).await?.is_none() {
                return Ok(false);
            }
            self.update(&id, Box::new(move |job| job.subscribe(tx)))
                .await?;
            Ok(true)
        })
    }
    /// Apply a guarded lifecycle transition and publish its event atomically.
    /// The default uses `update`; stores may override to also enqueue retries
    /// in the same transaction. Legacy store lookup errors remain errors.
    fn transition<'a>(
        &'a self,
        id: &str,
        transition: JobTransition,
    ) -> JobStoreFuture<'a, anyhow::Result<TransitionOutcome>> {
        let id = id.to_owned();
        Box::pin(async move {
            if self.get(&id).await?.is_none() {
                return Ok(TransitionOutcome::Missing);
            }
            let retry = matches!(transition, JobTransition::Retry);
            let (tx, rx) = tokio::sync::oneshot::channel();
            self.update(
                &id,
                Box::new(move |job| {
                    // Commit the transition even if the caller stopped waiting.
                    tx.send(job.transition(transition)).ok();
                }),
            )
            .await?;
            let outcome = rx.await?;
            if retry && outcome == TransitionOutcome::Applied {
                self.requeue(&id).await?;
            }
            Ok(outcome)
        })
    }
    /// Apply an in-place runtime or metadata mutation. Lifecycle callers must
    /// use `transition` so state and event publication remain indivisible.
    fn update<'a>(
        &'a self,
        id: &str,
        f: Box<dyn FnOnce(&mut Job) + Send>,
    ) -> JobStoreFuture<'a, anyhow::Result<()>>;
    /// Pop the oldest queued job id whose status is still `Queued`.
    fn next_queued<'a>(&'a self) -> JobStoreFuture<'a, anyhow::Result<Option<String>>>;
    /// Push a job id to the back of the queue (used after a retryable failure).
    fn requeue<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<()>>;
    /// Whether the store has reached its capacity limit.
    fn is_full<'a>(&'a self) -> JobStoreFuture<'a, bool>;
}

struct JobEntry {
    job: Arc<Job>,
    #[cfg(v4_inference)]
    language_hint: Option<gigastt_core::inference::v4::LanguageHint>,
}

impl JobEntry {
    fn legacy(job: Job) -> Self {
        Self {
            job: Arc::new(job),
            #[cfg(v4_inference)]
            language_hint: None,
        }
    }
}

/// In-memory FIFO job store with TTL eviction.
pub struct InMemoryJobStore {
    ready: tokio::sync::Notify,
    limits: RuntimeLimits,
    jobs: Mutex<HashMap<String, JobEntry>>,
    queue: Mutex<VecDeque<String>>,
}

impl InMemoryJobStore {
    /// Create a new store with the given limits.
    pub fn new(limits: RuntimeLimits) -> Self {
        Self {
            limits,
            ready: tokio::sync::Notify::new(),
            jobs: Mutex::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
        }
    }

    /// Evict terminal jobs whose TTL has expired. Must be called with both locks held.
    fn evict_expired_locked(
        &self,
        jobs: &mut HashMap<String, JobEntry>,
        queue: &mut VecDeque<String>,
    ) {
        let ttl = self.limits.jobs_ttl_secs;
        if ttl == 0 {
            return;
        }
        let now = gigastt_core::inference::now_timestamp();
        let previous = jobs.len();
        jobs.retain(|_, j| !(j.job.status.is_terminal() && now - j.job.updated_at > ttl as f64));
        if jobs.len() != previous {
            queue.retain(|id| jobs.contains_key(id));
        }
    }

    /// Terminal jobs release their bytes. One upload can cross the byte cap before a 429.
    fn at_capacity(&self, jobs: &HashMap<String, JobEntry>) -> bool {
        jobs.len() >= self.limits.jobs_max
            || jobs.values().map(|j| j.job.body.len()).sum::<usize>() >= self.limits.jobs_max_bytes
    }

    fn insert(&self, entry: JobEntry) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock();
        let mut queue = self.queue.lock();
        self.evict_expired_locked(&mut jobs, &mut queue);
        if self.at_capacity(&jobs) {
            return Err(JobStoreFull.into());
        }
        let id = entry.job.id.clone();
        jobs.insert(id.clone(), entry);
        queue.push_back(id.clone());
        self.ready.notify_one();
        Ok(id)
    }

    #[cfg(v4_inference)]
    pub(crate) fn create_with_language_hint(
        &self,
        job: Job,
        hint: gigastt_core::inference::v4::LanguageHint,
    ) -> anyhow::Result<String> {
        self.insert(JobEntry {
            job: Arc::new(job),
            language_hint: Some(hint),
        })
    }

    #[cfg(v4_inference)]
    pub(crate) fn language_hint(
        &self,
        id: &str,
    ) -> Option<gigastt_core::inference::v4::LanguageHint> {
        self.jobs.lock().get(id)?.language_hint
    }
}

impl JobStore for InMemoryJobStore {
    fn on_enqueue(&self) -> JobStoreFuture<'_, ()> {
        let mut ready = Box::pin(self.ready.notified());
        ready.as_mut().enable(); // Register now so burst arrivals wake distinct waiters.
        ready
    }

    fn create<'a>(&'a self, job: Job) -> JobStoreFuture<'a, anyhow::Result<String>> {
        Box::pin(async move { self.insert(JobEntry::legacy(job)) })
    }

    fn get<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<Option<Job>>> {
        let id = id.to_owned();
        Box::pin(async move {
            // Pin one version and copy the transcript after releasing the store lock.
            let snapshot = self.jobs.lock().get(&id).map(|entry| entry.job.clone());
            Ok(snapshot.map(Arc::unwrap_or_clone))
        })
    }

    fn status<'a>(
        &'a self,
        id: &str,
    ) -> JobStoreFuture<'a, anyhow::Result<Option<JobStatusResponse>>> {
        let id = id.to_owned();
        Box::pin(async move {
            let snapshot = self.jobs.lock().get(&id).map(|entry| entry.job.clone());
            Ok(snapshot.as_deref().map(job_status_response))
        })
    }

    fn subscribe<'a>(
        &'a self,
        id: &str,
        tx: JobEventSender,
    ) -> JobStoreFuture<'a, anyhow::Result<bool>> {
        let id = id.to_owned();
        Box::pin(async move {
            let mut jobs = self.jobs.lock();
            let Some(job) = jobs.get_mut(&id).map(|entry| &mut entry.job) else {
                return Ok(false);
            };
            if let Some(event) = job.terminal_event() {
                tx.publish(event); // Already terminal, so no subscription to retain.
            } else {
                Arc::make_mut(job).subscribe(tx);
            }
            Ok(true)
        })
    }

    fn transition<'a>(
        &'a self,
        id: &str,
        transition: JobTransition,
    ) -> JobStoreFuture<'a, anyhow::Result<TransitionOutcome>> {
        let id = id.to_owned();
        Box::pin(async move {
            let mut jobs = self.jobs.lock();
            let Some(job) = jobs.get_mut(&id).map(|entry| &mut entry.job) else {
                return Ok(TransitionOutcome::Missing);
            };
            if job.status.is_terminal() {
                return Ok(TransitionOutcome::Rejected(job.status));
            }
            let retry = matches!(transition, JobTransition::Retry);
            let outcome = Arc::make_mut(job).transition(transition);
            if retry && outcome == TransitionOutcome::Applied {
                self.queue.lock().push_back(id);
                self.ready.notify_one();
            }
            Ok(outcome)
        })
    }

    fn update<'a>(
        &'a self,
        id: &str,
        f: Box<dyn FnOnce(&mut Job) + Send>,
    ) -> JobStoreFuture<'a, anyhow::Result<()>> {
        let id = id.to_owned();
        Box::pin(async move {
            let mut jobs = self.jobs.lock();
            let Some(job) = jobs.get_mut(&id).map(|entry| &mut entry.job) else {
                return Err(anyhow::anyhow!("job not found"));
            };
            let job = Arc::make_mut(job);
            f(job);
            job.updated_at = gigastt_core::inference::now_timestamp();
            Ok(())
        })
    }

    fn next_queued<'a>(&'a self) -> JobStoreFuture<'a, anyhow::Result<Option<String>>> {
        Box::pin(async move {
            let mut jobs = self.jobs.lock();
            let mut queue = self.queue.lock();
            self.evict_expired_locked(&mut jobs, &mut queue);
            while let Some(id) = queue.pop_front() {
                if let Some(job) = jobs.get(&id).map(|entry| &entry.job)
                    && matches!(job.status, JobStatus::Queued)
                {
                    return Ok(Some(id));
                }
            }
            Ok(None)
        })
    }

    fn requeue<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<()>> {
        let id = id.to_owned();
        Box::pin(async move {
            self.queue.lock().push_back(id);
            self.ready.notify_one();
            Ok(())
        })
    }

    fn is_full<'a>(&'a self) -> JobStoreFuture<'a, bool> {
        Box::pin(async move {
            let mut jobs = self.jobs.lock();
            let mut queue = self.queue.lock();
            self.evict_expired_locked(&mut jobs, &mut queue);
            self.at_capacity(&jobs)
        })
    }
}

#[cfg(test)]
impl InMemoryJobStore {
    /// Shift a job's `updated_at` back in time for TTL eviction tests.
    pub async fn backdate(&self, id: &str, seconds: f64) {
        let mut jobs = self.jobs.lock();
        if let Some(job) = jobs.get_mut(id) {
            Arc::make_mut(&mut job.job).updated_at -= seconds;
        }
    }
}
