//! OpenAI-compatible audio transcriptions surface.

use axum::RequestExt;
use axum::body::{Bytes, HttpBody};
use axum::extract::{Multipart, Request, State};
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use std::sync::Arc;

use super::super::openai::{OpenAITranscriptionRequest, parse_openai_multipart};
use super::error::ApiError;
use super::export::ExportParams;
use super::state::AppState;
use super::stream::{producer::Output, start_stream};
use super::transcribe::run_file_transcription;
pub(super) const LOG_TARGET: &str = module_path!();

/// POST /v1/audio/transcriptions — OpenAI-compatible file transcription.
///
/// Compatibility surface for clients that speak the OpenAI Audio Transcriptions
/// API (llama-swap, Hermes Agent, OpenAI SDKs with a custom `base_url`):
/// `multipart/form-data` with required `file` and optional
/// `model` / `response_format` / `language` / `timestamp_granularities[]` /
/// `stream`.
///
/// | `response_format` | Body |
/// |---|---|
/// | `json` (default) | `{"text":"..."}` |
/// | `text` | plain text |
/// | `srt` / `vtt` | captions |
/// | `verbose_json` | Whisper-style JSON (`task`, `language`, `duration`, `text`, optional `segments`/`words`) |
///
/// With `stream=true` (only with `json`/`text`): SSE of
/// `transcript.text.delta` events, a final `transcript.text.done`, then
/// `data: [DONE]`. Progressive deltas come from the real chunked encoder path.
///
/// Reuses the same inference pipeline as [`super::transcribe::transcribe`]. `model` is accepted
/// and ignored (single loaded head). For diarization, telephony codecs, or
/// native export knobs use `/v1/transcribe`.
pub async fn openai_transcriptions(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    transcribe_multipart(state, parse_openai_multipart(multipart, None).await?).await
}

pub(crate) async fn openai_transcriptions_admitted(
    State(state): State<Arc<AppState>>,
    axum::Extension(permit): axum::Extension<super::super::upload::UploadPermit>,
    request: Request,
) -> Result<Response, ApiError> {
    let upper = request.body().size_hint().upper();
    let multipart = request
        .extract::<Multipart, _>()
        .await
        .map_err(IntoResponse::into_response)?;
    let mut req = parse_openai_multipart(multipart, upper).await?;
    req.file = permit.retain(req.file);
    transcribe_multipart(state, req).await
}

async fn transcribe_multipart(
    state: Arc<AppState>,
    req: OpenAITranscriptionRequest,
) -> Result<Response, ApiError> {
    if req.options.stream {
        return openai_transcriptions_stream(state, req.file).await;
    }
    // The OpenAI-compatible alias does not expose diarization, so no outcome sink.
    let result = run_file_transcription(&state, req.file, &ExportParams::default(), None).await?;
    Ok(super::super::openai::render_openai_response(
        &result,
        &req.options,
    ))
}

/// OpenAI `stream=true` path: chunked file transcription as SSE transcript events.
///
/// Uses the same lazy [`AudioChunks`] open as native `/v1/transcribe/stream`
/// (reserve pool first, probe duration, decode on demand) so large uploads
/// cannot expand full PCM before inference.
async fn openai_transcriptions_stream(
    state: Arc<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let (watchdog, rx, response_partial) = start_stream(&state, body, 32, |send| {
        Output::OpenAi(super::super::openai::OpenAIStreamAssembler::new(), send)
    })
    .await?;
    let stream = watchdog
        .response(rx, move || {
            let mut error = serde_json::json!({
                "type": "error", "code": "inference_timeout",
                "message": "Transcription made no progress within the configured timeout.",
            });
            if let Some(segment) = response_partial.get() {
                error["partial"] = serde_json::to_value(segment).unwrap_or(serde_json::Value::Null);
            }
            vec![error.to_string()]
        })
        .map(|data| Ok::<_, std::convert::Infallible>(super::super::openai::sse_event_data(data)));

    Ok(Sse::new(stream)
        .keep_alive(super::stream::keep_alive())
        .into_response())
}
