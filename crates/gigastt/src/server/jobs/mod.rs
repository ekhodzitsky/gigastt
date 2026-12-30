//! Asynchronous job queue for long-file and batch transcription.
//!
//! The queue is intentionally decoupled from the HTTP surface via the
//! [`JobStore`] trait so a persistent backend (e.g. SQLite) can plug in
//! later without touching the handlers.

mod events;
mod executor;
mod queue;
mod store;
use super::file_input::ExportParams;
use gigastt_core::error::GigasttError;

pub use events::{JobEvent, JobEventSender, MAX_JOB_EVENT_PROGRESS, job_event_channel};
pub use executor::RealJobExecutor;
pub use queue::{JobExecution, JobQueue};
pub use store::{InMemoryJobStore, Job, JobStatus, JobStatusResponse, JobStore, JobStoreFuture};

#[cfg(test)]
pub(crate) use queue::broadcast_event;
#[cfg(test)]
pub(crate) use store::job_status_response;
pub use store::{JobStoreFull, JobTransition, TransitionOutcome};

pub(super) const FILE_ZERO_CONTEXT_PARAMS_ERROR: &str =
    "File zero context requires mono routing without VAD, diarization, split channels or hotwords.";

pub(super) fn validate_file_zero_context_params(params: &ExportParams) -> anyhow::Result<()> {
    if params.channels.as_deref() == Some("split")
        || params.diarization == Some(true)
        || params.vad == Some(true)
        || params.hotwords().is_some_and(|h| !h.phrases.is_empty())
    {
        let message = FILE_ZERO_CONTEXT_PARAMS_ERROR.into();
        return Err(GigasttError::InvalidInput { message }.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
