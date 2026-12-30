//! Asynchronous job API handlers (`/v1/jobs`).

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use futures_util::stream::{Stream, unfold};
use serde::Serialize;
use std::sync::Arc;

use super::super::config::{RuntimeLimits, pool_retry_after_ms, pool_retry_after_secs};
use super::super::file_transcribe::FileTranscribeOpts;
use super::super::jobs::{
    Job, JobStatus, JobStoreFull, JobTransition, TransitionOutcome, job_event_channel,
};

use super::error::{ApiError, api_error};
use super::export::ExportParams;
use super::state::{AppState, JobServerState};
use super::transcribe::render_transcript;

/// POST /v1/jobs response.
#[derive(Serialize)]
pub struct JobSubmitResponse {
    pub job_id: String,
    pub status: &'static str,
    pub created_at: f64,
}

/// Return the job server state or a 404 if the async job API is disabled.
fn require_jobs(state: &AppState) -> Result<&JobServerState, ApiError> {
    state.jobs.as_ref().ok_or_else(|| {
        api_error(
            StatusCode::NOT_FOUND,
            "Job API is not enabled",
            "jobs_disabled",
        )
    })
}

/// Map job status and result lookups to the same HTTP errors.
fn map_job_read<T>(result: anyhow::Result<Option<T>>, id: &str) -> Result<T, ApiError> {
    match result {
        Ok(Some(job)) => Ok(job),
        Ok(None) => Err(api_error(
            StatusCode::NOT_FOUND,
            "Job not found",
            "job_not_found",
        )),
        Err(e) => {
            tracing::error!("Failed to get job {id}: {e:#}");
            Err(internal("Failed to read job status"))
        }
    }
}

fn internal(message: &str) -> ApiError {
    api_error(StatusCode::INTERNAL_SERVER_ERROR, message, "internal")
}

fn queue_full(limits: &RuntimeLimits) -> ApiError {
    let retry_after = pool_retry_after_secs(limits).to_string();
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(header::RETRY_AFTER, retry_after)],
        Json(serde_json::json!({
            "error": "Job queue is full", "code": "queue_full",
            "retry_after_ms": pool_retry_after_ms(limits),
        })),
    )
        .into_response()
        .into()
}

/// POST /v1/jobs — enqueue a long audio file for asynchronous transcription.
///
/// Accepts the same body and query parameters as `/v1/transcribe`. Returns 202
/// with the job id; use `GET /v1/jobs/{id}` to poll and
/// `GET /v1/jobs/{id}/result` to fetch the finished transcript.
pub async fn submit_job(
    State(state): State<Arc<AppState>>,
    Query(params): Query<ExportParams>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let jobs = require_jobs(&state)?;
    let limits = state.limits.load();
    let create = |job| jobs.store.create(job);
    submit_job_for_using(jobs, &limits, (params, body), Some(&state.engine), create).await
}

pub(super) async fn submit_job_for_using<Fut: Future<Output = anyhow::Result<String>>>(
    jobs: &JobServerState,
    limits: &RuntimeLimits,
    (params, body): (ExportParams, Bytes),
    engine: Option<&arc_swap::ArcSwap<gigastt_core::inference::Engine>>,
    create: impl FnOnce(Job) -> Fut,
) -> Result<Response, ApiError> {
    let unavailable = StatusCode::SERVICE_UNAVAILABLE;
    let stopping = || api_error(unavailable, "Server is shutting down", "shutting_down");
    if jobs.queue.is_stopping() {
        return Err(stopping());
    }
    super::transcribe::validate_audio_body(&body, limits)?;
    if jobs.store.is_full().await {
        return Err(queue_full(limits));
    }
    let raw = super::resolve_file_input(&params)?;
    super::export::export_format(&params)?;
    if let Some(engine) = engine {
        let max_secs = limits.max_audio_secs_opt();
        FileTranscribeOpts::validated(&params, &engine.load(), raw, max_secs)
            .map_err(super::transcribe::file_option_error)?;
    }
    let _write = jobs.queue.begin_create().ok_or_else(stopping)?;
    let job = Job::queued(body, params);
    let created_at = job.created_at;
    let job_id = create(job).await.map_err(|e| {
        if e.is::<JobStoreFull>() {
            return queue_full(limits);
        }
        tracing::error!("Failed to create job: {e:#}");
        internal("Failed to enqueue job")
    })?;
    let response = JobSubmitResponse {
        job_id,
        status: "queued",
        created_at,
    };
    Ok((StatusCode::ACCEPTED, Json(response)).into_response())
}

/// GET /v1/jobs/{id} — poll job status and progress.
pub async fn get_job(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Response, ApiError> {
    let jobs = require_jobs(&state)?;
    get_job_for(jobs, id).await
}
pub(super) async fn get_job_for(jobs: &JobServerState, id: String) -> Result<Response, ApiError> {
    let status = map_job_read(jobs.store.status(&id).await, &id)?;
    Ok(Json(status).into_response())
}

/// GET /v1/jobs/{id}/result — fetch the finished transcription.
pub async fn get_job_result(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Response, ApiError> {
    let jobs = require_jobs(&state)?;
    get_job_result_for(jobs, id).await
}
pub(super) async fn get_job_result_for(
    jobs: &JobServerState,
    id: String,
) -> Result<Response, ApiError> {
    let job = map_job_read(jobs.store.get(&id).await, &id)?;
    if !matches!(job.status, JobStatus::Done) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Job is not finished",
            "job_not_finished",
        ));
    }
    let Some(result) = job.result else {
        tracing::error!(job_id = %id, "Done job is missing result");
        return Err(internal("Job result is missing"));
    };
    render_transcript(result, &job.params, job.diarization)
}

/// DELETE /v1/jobs/{id} — cancel a queued or processing job.
pub async fn cancel_job(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Response, ApiError> {
    let jobs = require_jobs(&state)?;
    cancel_job_for(jobs, id).await
}
pub(super) async fn cancel_job_for(
    jobs: &JobServerState,
    id: String,
) -> Result<Response, ApiError> {
    match jobs.store.transition(&id, JobTransition::Cancel).await {
        Ok(TransitionOutcome::Applied) => {}
        Ok(TransitionOutcome::Rejected(_)) => {
            return Err(api_error(
                StatusCode::CONFLICT,
                "Job cannot be cancelled",
                "job_not_cancellable",
            ));
        }
        Ok(TransitionOutcome::Missing) => {
            return Err(api_error(
                StatusCode::NOT_FOUND,
                "Job not found",
                "job_not_found",
            ));
        }
        Err(e) => {
            tracing::error!("Failed to cancel job {id}: {e:#}");
            return Err(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to cancel job",
                "internal",
            ));
        }
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// GET /v1/jobs/{id}/events — SSE stream of progress / done / failed / cancelled.
pub async fn job_events(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, std::convert::Infallible>>>, ApiError> {
    let jobs = require_jobs(&state)?;
    job_events_for(jobs, id).await
}
pub(super) async fn job_events_for(
    jobs: &JobServerState,
    id: String,
) -> Result<Sse<impl Stream<Item = Result<Event, std::convert::Infallible>> + use<>>, ApiError> {
    let (tx, rx) = job_event_channel();
    match jobs.store.subscribe(&id, tx).await {
        Ok(true) => {}
        Ok(false) => {
            return Err(api_error(
                StatusCode::NOT_FOUND,
                "Job not found",
                "job_not_found",
            ));
        }
        Err(e) => {
            tracing::error!("Failed to subscribe to job {id}: {e:#}");
            return Err(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to subscribe to job",
                "internal",
            ));
        }
    }

    // End the SSE response on the terminal event even if a job snapshot
    // elsewhere still retains a cloned sender.
    let stream = unfold(Some(rx), |receiver| async move {
        let mut receiver = receiver?;
        let event = receiver.recv().await?;
        let next = (!event.is_terminal()).then_some(receiver);
        Some((Ok(job_event_frame(&event)?), next))
    });
    Ok(Sse::new(stream).keep_alive(KeepAlive::new().text("")))
}

pub(super) fn job_event_frame(event: &impl Serialize) -> Option<Event> {
    Event::default()
        .json_data(event)
        .inspect_err(|_| {
            tracing::error!("Job event serialization failed, closing SSE stream");
        })
        .ok()
}
