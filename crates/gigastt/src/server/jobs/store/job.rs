//! State and events for one transcription job.

use super::super::events::{JobEvent, JobEventSender};
use crate::server::file_input::ExportParams;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Lifecycle status of a transcription job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    /// Waiting for a worker slot.
    Queued,
    /// Currently holding a triplet and transcribing.
    Processing,
    /// Finished successfully; result is available.
    Done,
    /// Failed after exhausting retries.
    Failed,
    /// Cancelled by the client or by shutdown.
    Cancelled,
}

impl JobStatus {
    /// Whether the job has reached a terminal state.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

/// A transcription job.
#[derive(Debug, Clone)]
pub struct Job {
    pub id: String,
    pub status: JobStatus,
    /// Raw uploaded audio bytes.
    pub body: Bytes,
    /// Export / post-processing parameters captured at submission.
    pub params: ExportParams,
    pub created_at: f64,
    pub updated_at: f64,
    pub processed_seconds: f64,
    /// Total audio duration in seconds, set once the body is decoded.
    pub total_seconds: f64,
    /// Number of execution attempts made so far.
    pub attempts: u32,
    /// Populated when status becomes `Done`.
    pub result: Option<gigastt_core::inference::TranscribeResult>,
    /// Speaker-labeling outcome for the result endpoint. Absent unless requested.
    pub diarization: Option<gigastt_core::inference::DiarizationOutcome>,
    /// Populated when status becomes `Failed`.
    pub error: Option<String>,
    /// Active SSE listeners.
    pub event_channels: Vec<JobEventSender>,
    /// Set during inference. DELETE requests cancellation at the next decode step.
    /// This live handle is never serialized and is cleared on exit or retry.
    pub abort: Option<Arc<AtomicBool>>,
    /// Shared with a blocking run, so late cancellation can still publish its
    /// final partial after the watchdog has already returned to the worker.
    pub partial: Option<Arc<gigastt_core::inference::TranscriptSnapshot>>,
}

/// Bound listeners even for queued jobs that publish no progress.
pub(crate) const MAX_JOB_EVENT_SUBSCRIBERS: usize = 32;

impl Job {
    /// Create a new queued job.
    pub fn queued(body: Bytes, params: ExportParams) -> Self {
        let now = gigastt_core::inference::now_timestamp();
        Self {
            id: uuid::Uuid::now_v7().to_string(),
            status: JobStatus::Queued,
            body,
            params,
            created_at: now,
            updated_at: now,
            processed_seconds: 0.0,
            total_seconds: 0.0,
            attempts: 0,
            result: None,
            diarization: None,
            error: None,
            event_channels: Vec::new(),
            abort: None,
            partial: None,
        }
    }

    /// The store holds its mutation lock through event delivery and manages retries.
    pub(super) fn transition(&mut self, transition: JobTransition) -> TransitionOutcome {
        self.status = match (self.status, transition) {
            (JobStatus::Queued, JobTransition::Start) => {
                self.attempts += 1;
                JobStatus::Processing
            }
            (JobStatus::Processing, JobTransition::Complete(result)) => {
                self.processed_seconds = result.duration_s;
                self.result = Some(result);
                self.partial = None;
                JobStatus::Done
            }
            (JobStatus::Processing, JobTransition::Fail(error)) => {
                self.error = Some(error);
                JobStatus::Failed
            }
            (JobStatus::Processing, JobTransition::Retry) => {
                self.abort = None;
                JobStatus::Queued
            }
            (status, JobTransition::Cancel) if !status.is_terminal() => {
                if let Some(abort) = &self.abort {
                    abort.store(true, Ordering::Relaxed);
                }
                JobStatus::Cancelled
            }
            _ => return TransitionOutcome::Rejected(self.status),
        };
        self.updated_at = gigastt_core::inference::now_timestamp();
        if self.status.is_terminal() {
            self.body = Bytes::new();
            self.abort = None;
        }
        self.broadcast(self.terminal_event().unwrap_or(JobEvent::Progress {
            percent: 0,
            processed_seconds: 0.0,
        }));
        TransitionOutcome::Applied
    }

    pub(super) fn terminal_event(&self) -> Option<JobEvent> {
        match self.status {
            JobStatus::Done => Some(JobEvent::Done),
            JobStatus::Failed => Some(JobEvent::Failed {
                error: self
                    .error
                    .clone()
                    .unwrap_or_else(|| "Transcription failed.".into()),
            }),
            JobStatus::Cancelled => Some(JobEvent::Cancelled),
            _ => None,
        }
    }

    /// Publish while holding the store mutation lock; never restore a stale
    /// subscriber list or send progress after a terminal transition.
    pub(crate) fn broadcast(&mut self, event: JobEvent) {
        let compatible = matches!(
            (&event, self.status),
            (JobEvent::Done, JobStatus::Done)
                | (JobEvent::Failed { .. }, JobStatus::Failed)
                | (JobEvent::Cancelled, JobStatus::Cancelled)
        ) || (!event.is_terminal() && !self.status.is_terminal());
        if !compatible {
            return;
        }
        self.event_channels
            .retain(|tx| tx.publish(event.clone()) && !event.is_terminal());
    }

    /// Evict the oldest live listener when the subscriber limit is reached.
    pub(crate) fn subscribe(&mut self, tx: JobEventSender) {
        if let Some(event) = self.terminal_event() {
            let _ = tx.publish(event); // A disconnected client needs no further events.
            return;
        }
        self.event_channels.retain(|tx| !tx.is_closed());
        if self.event_channels.len() >= MAX_JOB_EVENT_SUBSCRIBERS {
            self.event_channels.remove(0);
        }
        self.event_channels.push(tx);
    }
}

/// Guarded metadata transitions. Runtime handles are registered separately.
pub enum JobTransition {
    /// Claim a queued job and count this attempt.
    Start,
    /// Finish a processing job successfully.
    Complete(gigastt_core::inference::TranscribeResult),
    /// Fail a processing job with a sanitized public error.
    Fail(String),
    /// Requeue a processing job without releasing its upload.
    Retry,
    /// Cancel a queued or processing job and signal its runtime handle.
    Cancel,
}

/// Result observed under the same lock as the attempted transition.
#[derive(Debug, PartialEq, Eq)]
pub enum TransitionOutcome {
    Applied,
    Rejected(JobStatus),
    Missing,
}
