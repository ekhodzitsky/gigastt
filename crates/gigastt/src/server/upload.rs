//! Admission for encoded HTTP uploads, before any body extractor buffers data.

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[derive(Clone)]
pub(crate) struct UploadAdmission {
    slots: Arc<Semaphore>,
    retry_after_secs: u64,
}

impl UploadAdmission {
    pub(crate) fn new(capacity: usize, retry_after_secs: u64) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(capacity.max(1))),
            retry_after_secs,
        }
    }
}

#[derive(Clone)]
pub(crate) struct UploadPermit {
    _permit: Arc<OwnedSemaphorePermit>,
}

impl UploadPermit {
    /// Keep admission attached to every clone/slice of the retained input.
    pub(crate) fn retain(&self, data: Bytes) -> Bytes {
        struct RetainedInput {
            data: Bytes,
            _permit: UploadPermit,
        }
        impl AsRef<[u8]> for RetainedInput {
            fn as_ref(&self) -> &[u8] {
                &self.data
            }
        }
        Bytes::from_owner(RetainedInput {
            data,
            _permit: self.clone(),
        })
    }
}

pub(crate) async fn admit(
    State(admission): State<UploadAdmission>,
    mut request: Request,
    next: Next,
) -> Response {
    if request.method() != Method::POST
        || !matches!(
            request.uri().path(),
            "/v1/transcribe" | "/v1/transcribe/stream" | "/v1/audio/transcriptions" | "/v1/jobs"
        )
    {
        return next.run(request).await;
    }
    let Ok(permit) = admission.slots.clone().try_acquire_owned() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, admission.retry_after_secs.to_string())],
            Json(serde_json::json!({
                "error": "Upload capacity exhausted, try again later",
                "code": "upload_busy",
                "retry_after_ms": admission.retry_after_secs.saturating_mul(1000).min(u32::MAX as u64),
            })),
        )
            .into_response();
    };
    let permit = UploadPermit {
        _permit: Arc::new(permit),
    };
    request.extensions_mut().insert(permit.clone());
    let response = next.run(request).await;
    // Body extraction and jobs-store insertion are covered by this owner.
    // Transcription adapters additionally retain an owner in their input Bytes.
    drop(permit);
    response
}

#[cfg(test)]
mod tests;
