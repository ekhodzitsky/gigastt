//! Admission and cancellation for the single native file inference slot.
use super::{FileFamily, FileRunner};
use crate::server::http::error::{
    ApiError, api_error, api_inference_timeout_error, api_timeout_error,
};
use axum::{body::Bytes, http::StatusCode};
use gigastt_core::{
    error::GigasttError,
    inference::{TranscribeResult, v4::LanguageHint},
};
use serde_json::json;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
pub(super) enum RunError {
    PoolTimeout,
    Timeout,
    Core(GigasttError),
    Join,
}
impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PoolTimeout => f.write_str("pool checkout timed out"),
            Self::Timeout => f.write_str("inference_timeout"),
            Self::Core(e) => e.fmt(f),
            Self::Join => f.write_str("native inference task failed"),
        }
    }
}
impl std::error::Error for RunError {}
impl From<GigasttError> for RunError {
    fn from(e: GigasttError) -> Self {
        Self::Core(e)
    }
}
pub(super) fn api_run_error(error: RunError, runner: &FileRunner) -> ApiError {
    match error {
        RunError::PoolTimeout => api_timeout_error(&runner.limits),
        RunError::Timeout => api_inference_timeout_error(None),
        RunError::Core(GigasttError::Cancelled) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Transcription cancelled",
            "cancelled",
        ),
        RunError::Core(e @ GigasttError::AudioTooLong { .. }) => {
            api_error(StatusCode::PAYLOAD_TOO_LARGE, &e.to_string(), e.code())
        }
        RunError::Core(e @ GigasttError::InvalidAudio { .. }) => {
            tracing::warn!("v4 audio rejected: {e:#}");
            let ceiling = if matches!(runner.family, FileFamily::V4Vad) {
                runner.max_audio_seconds()
            } else {
                30.0
            };
            api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                &format!(
                    "Invalid audio: provide a supported file containing 20ms to {ceiling}s of mono audio"
                ),
                e.code(),
            )
        }
        other => {
            tracing::error!("v4 inference failed: {other:#}");
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Transcription failed",
                "internal",
            )
        }
    }
}
struct AbortOnDrop(Arc<AtomicBool>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
async fn cancelled(flag: &AtomicBool, shutdown: &CancellationToken) {
    loop {
        if flag.load(Ordering::Relaxed) {
            return;
        }
        tokio::select! {_ = shutdown.cancelled()=>return,_ = tokio::time::sleep(Duration::from_millis(10))=>{}}
    }
}
async fn deadline(seconds: u64) {
    if seconds == 0 {
        std::future::pending::<()>().await;
    } else {
        tokio::time::sleep(Duration::from_secs(seconds)).await;
    }
}
impl FileRunner {
    pub(super) fn max_audio_seconds(&self) -> f64 {
        let ceiling = self.family.audio_ceiling() as f64;
        self.limits
            .max_audio_secs_opt()
            .unwrap_or(ceiling)
            .min(ceiling)
    }

    pub(super) fn file_vad_capability(&self) -> Option<serde_json::Value> {
        matches!(self.family, FileFamily::V4Vad)
            .then(|| json!({"type": "gigaam", "max_audio_seconds": self.max_audio_seconds()}))
    }

    pub(super) async fn run(
        &self,
        body: Bytes,
        hint: LanguageHint,
        abort: Arc<AtomicBool>,
    ) -> Result<TranscribeResult, RunError> {
        let _abort = AbortOnDrop(abort.clone());
        let permit = tokio::select! {
            biased;
            _=cancelled(&abort,&self.shutdown)=>return Err(GigasttError::Cancelled.into()),
            _=deadline(self.limits.pool_checkout_timeout_secs.max(1))=>return Err(RunError::PoolTimeout),
            p=self.slot.clone().acquire_owned()=>p.map_err(|_|GigasttError::Cancelled)?,
        };
        let decode = self
            .decode
            .clone()
            .ok_or_else(|| GigasttError::InvalidInput {
                message: "file transcription disabled".into(),
            })?;
        let limit = self.limits.max_audio_secs_opt();
        let run_abort = abort.clone();
        let task = self.tracker.spawn_blocking(move || {
            // Keep memory/admission and the request slot through the actual
            // native completion, even if the client timed out/disconnected.
            let _permit = permit;
            decode(body, limit, hint, &run_abort)
        });
        tokio::select! {
            biased;
            _=cancelled(&abort,&self.shutdown)=>Err(GigasttError::Cancelled.into()),
            _=deadline(self.limits.inference_timeout_secs)=>Err(RunError::Timeout),
            result=task=>result.map_err(|_|RunError::Join)?.map_err(Into::into),
        }
    }
}
