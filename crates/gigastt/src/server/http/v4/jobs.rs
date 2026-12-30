//! Queue admission, cancellation and result access for full-context file jobs.
use super::super::{
    error::{ApiError, api_error},
    export::ExportParams,
    jobs_api,
    state::JobServerState,
};
use super::{FileFamily, FileParams, FileRunner, FileState, RunError, validate_params};
use crate::server::jobs::{JobExecution, JobStatus, JobStore};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{StatusCode, Uri},
    response::{IntoResponse, Response},
};
use gigastt_core::{
    error::GigasttError,
    inference::{TranscribeResult, v4::LanguageHint},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

async fn register_abort(store: &dyn JobStore, id: &str) -> anyhow::Result<Arc<AtomicBool>> {
    let abort = Arc::new(AtomicBool::new(false));
    store
        .update(id, {
            let abort = abort.clone();
            Box::new(move |j| {
                if j.status == JobStatus::Cancelled {
                    abort.store(true, Ordering::Relaxed);
                }
                if j.status == JobStatus::Processing {
                    j.abort = Some(abort);
                }
            })
        })
        .await?;
    Ok(abort)
}

impl FileRunner {
    fn job_hint(&self, id: &str, params: ExportParams) -> anyhow::Result<LanguageHint> {
        validate_params(
            &FileParams {
                export: params,
                ..Default::default()
            },
            self.style,
            self.family,
        )
        .map_err(|_| GigasttError::InvalidInput {
            message: "Unsupported v4 file job options".into(),
        })?;
        let hint = match self.family {
            FileFamily::V4 | FileFamily::V4Vad | FileFamily::V4Ctc => LanguageHint::default(),
            FileFamily::MultilingualV2(_) => self
                .job_store
                .as_ref()
                .and_then(|store| store.language_hint(id))
                .ok_or_else(|| anyhow::anyhow!("missing stored Multilingual-v2 job hint"))?,
        };
        Ok(hint)
    }
}

impl JobExecution for FileRunner {
    async fn execute(
        &self,
        id: &str,
        store: Arc<dyn JobStore>,
        body: Bytes,
        params: ExportParams,
    ) -> anyhow::Result<TranscribeResult> {
        let abort = register_abort(store.as_ref(), id).await?;
        let hint = self.job_hint(id, params)?;
        let result = self.run(body, hint, abort).await.map_err(|e| match e {
            RunError::Core(e) => anyhow::Error::new(e),
            other => anyhow::Error::new(other),
        })?;
        let duration = result.duration_s;
        store
            .update(
                id,
                Box::new(move |j| {
                    if j.status == JobStatus::Processing {
                        j.total_seconds = duration;
                    }
                }),
            )
            .await?;
        Ok(result)
    }
}

fn require_jobs(state: &FileState) -> Result<&JobServerState, ApiError> {
    state.jobs.as_ref().ok_or_else(|| {
        api_error(
            StatusCode::NOT_FOUND,
            "Job API is not enabled",
            "jobs_disabled",
        )
    })
}

pub(super) async fn submit_job(
    State(state): State<Arc<FileState>>,
    uri: Uri,
    body: Bytes,
) -> Result<Response, ApiError> {
    let params = FileParams::parse(&uri)?;
    let hint = validate_params(&params, state.runner.style, state.runner.family)?;
    let jobs = require_jobs(&state)?;
    let limits = &state.runner.limits;
    let input = (params.export, body);
    if matches!(state.runner.family, FileFamily::MultilingualV2(_)) {
        let store = state.runner.job_store.as_ref().ok_or_else(|| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to enqueue job",
                "internal",
            )
        })?;
        jobs_api::submit_job_for_using(jobs, limits, input, None, |job| async move {
            store.create_with_language_hint(job, hint)
        })
        .await
    } else {
        let create = |job| jobs.store.create(job);
        jobs_api::submit_job_for_using(jobs, limits, input, None, create).await
    }
}

pub(super) async fn job_status(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    jobs_api::get_job_for(require_jobs(&state)?, id).await
}

pub(super) async fn job_result(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    jobs_api::get_job_result_for(require_jobs(&state)?, id).await
}

pub(super) async fn job_cancel(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    jobs_api::cancel_job_for(require_jobs(&state)?, id).await
}

pub(super) async fn job_events(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    Ok(jobs_api::job_events_for(require_jobs(&state)?, id)
        .await?
        .into_response())
}
