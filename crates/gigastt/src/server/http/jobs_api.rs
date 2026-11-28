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

use super::super::config::{pool_retry_after_ms, pool_retry_after_secs};
use super::super::jobs::{
    JobStatus, JobStore, JobStoreFull, JobTransition, TransitionOutcome, job_event_channel,
};

use super::error::{ApiError, api_error};
use super::export::{ExportParams, render_export_response};
use super::state::{AppState, JobServerState};
use super::transcribe::TranscribeResponse;

/// POST /v1/jobs response.
#[derive(Serialize)]
pub struct JobSubmitResponse {
    pub job_id: String,
    pub status: &'static str,
    pub created_at: f64,
}

/// Return the job server state or a 404 if the async job API is disabled.
#[allow(clippy::result_large_err)]
fn require_jobs(state: &AppState) -> Result<&JobServerState, ApiError> {
    state.jobs.as_ref().ok_or_else(|| {
        api_error(
            StatusCode::NOT_FOUND,
            "Job API is not enabled",
            "jobs_disabled",
        )
    })
}

/// Fetch a job by id, mapping store errors to the standard HTTP responses.
async fn load_job(store: &dyn JobStore, id: &str) -> Result<super::super::jobs::Job, ApiError> {
    map_job_read(store.get(id).await, id)
}

#[allow(clippy::result_large_err)]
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
            Err(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to read job status",
                "internal",
            ))
        }
    }
}

#[allow(clippy::result_large_err)]
fn queue_full(limits: &super::super::config::RuntimeLimits) -> ApiError {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(
            header::RETRY_AFTER,
            pool_retry_after_secs(limits).to_string(),
        )],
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
    submit_job_for(jobs, &limits, params, body).await
}
pub(super) async fn submit_job_for(
    jobs: &JobServerState,
    limits: &super::super::config::RuntimeLimits,
    params: ExportParams,
    body: Bytes,
) -> Result<Response, ApiError> {
    submit_job_for_using(jobs, limits, params, body, |job| jobs.store.create(job)).await
}

pub(super) async fn submit_job_for_using<F, Fut>(
    jobs: &JobServerState,
    limits: &super::super::config::RuntimeLimits,
    params: ExportParams,
    body: Bytes,
    create: F,
) -> Result<Response, ApiError>
where
    F: FnOnce(super::super::jobs::Job) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<String>>,
{
    if body.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "Empty request body",
            "empty_body",
        ));
    }
    if body.len() > limits.body_limit_bytes {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body exceeds the configured size limit",
            "payload_too_large",
        ));
    }
    // Preserve advisory backpressure for stores using the original error
    // contract; typed create errors below cover concurrent admission races.
    if jobs.store.is_full().await {
        return Err(queue_full(limits));
    }
    let split_channels = params.channels.as_deref() == Some("split");
    let request_diarization = params.diarization == Some(true);
    if split_channels && request_diarization {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "channels=split and diarization=true are mutually exclusive",
            "conflicting_modes",
        ));
    }

    let job = super::super::jobs::Job::queued(body, params);
    let created_at = job.created_at;
    let id = match create(job).await {
        Ok(id) => id,
        Err(e) if e.is::<JobStoreFull>() => return Err(queue_full(limits)),
        Err(e) => {
            tracing::error!("Failed to create job: {e:#}");
            return Err(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to enqueue job",
                "internal",
            ));
        }
    };
    Ok((
        StatusCode::ACCEPTED,
        Json(JobSubmitResponse {
            job_id: id,
            status: "queued",
            created_at,
        }),
    )
        .into_response())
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
    let job = load_job(&*jobs.store, &id).await?;
    if !matches!(job.status, JobStatus::Done) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Job is not finished",
            "job_not_finished",
        ));
    }
    // Read before `result` is moved out below; the outcome is `Copy`.
    let diarization = job
        .diarization
        .and_then(super::transcribe::diarization_notice);
    let Some(result) = job.result else {
        tracing::error!(job_id = %id, "Done job is missing result");
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Job result is missing",
            "internal",
        ));
    };
    if let Some(rendered) = render_export_response(&result, &job.params)? {
        Ok(rendered)
    } else {
        let segments = if job.params.segments.unwrap_or(false) {
            Some(gigastt_core::export::to_transcript_segments(&result.words))
        } else {
            None
        };
        Ok(Json(TranscribeResponse {
            text: result.text,
            words: result.words,
            duration: result.duration_s,
            confidence: result.confidence,
            segments,
            diarization,
        })
        .into_response())
    }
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
        let next = if event.is_terminal() {
            None
        } else {
            Some(receiver)
        };
        let event = Event::default().data(serde_json::to_string(&event).unwrap_or_default());
        Some((Ok(event), next))
    });

    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(15))
            .text(""),
    ))
}
