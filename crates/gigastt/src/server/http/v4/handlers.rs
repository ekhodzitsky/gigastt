//! HTTP and streaming responses for the explicit full-context file profiles.
use super::super::{
    ReadinessResponse,
    error::{ApiError, api_error},
    export::{ExportParams, render_export_response},
    stream::sse_data_payload,
    transcribe::TranscribeResponse,
};
use super::{
    FileFamily, FileParams, FileRunner, FileState, api_run_error, style_name, unsupported,
    validate_body, validate_multilingual_openai_query, validate_params, validate_vad_openai_query,
};
use crate::server::{
    openai::{
        OpenAIResponseFormat, OpenAITranscriptionOptions, parse_v4_openai_multipart,
        render_openai_response,
    },
    upload::UploadPermit,
};
use axum::{
    Extension, Json,
    body::{Bytes, to_bytes},
    extract::{Multipart, State, ws::WebSocketUpgrade},
    http::{HeaderMap, StatusCode, Uri},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use gigastt_core::inference::{TranscribeResult, TranscriptSegment};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

fn normal_response(result: TranscribeResult, params: &ExportParams) -> Result<Response, ApiError> {
    if let Some(response) = render_export_response(&result, params)? {
        return Ok(response);
    }
    let segments = params
        .segments
        .unwrap_or(false)
        .then(|| gigastt_core::export::to_transcript_segments(&result.words));
    Ok(Json(TranscribeResponse {
        text: result.text,
        words: result.words,
        duration: result.duration_s,
        confidence: result.confidence,
        segments,
        diarization: None,
    })
    .into_response())
}

pub(super) async fn transcribe(
    State(state): State<Arc<FileState>>,
    uri: Uri,
    Extension(permit): Extension<UploadPermit>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let params = FileParams::parse(&uri)?;
    let hint = validate_params(&params, state.runner.style, state.runner.family)?;
    validate_body(&state.runner.limits, &body)?;
    let result = state
        .runner
        .run(permit.retain(body), hint, Arc::new(AtomicBool::new(false)))
        .await
        .map_err(|e| api_run_error(e, &state.runner))?;
    normal_response(result, &params.export)
}

fn final_payload(result: TranscribeResult) -> String {
    let mut seg = TranscriptSegment::empty_final();
    seg.text = result.text;
    seg.committed = seg.text.clone();
    seg.words = result.words;
    seg.confidence = result.confidence;
    sse_data_payload(&Ok(seg))
}

async fn error_payload(error: ApiError) -> String {
    let response = error.into_response();
    let bytes = to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap_or_default();
    let mut payload: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"error":"Transcription failed","code":"internal"}));
    payload["type"] = json!("error");
    payload["message"] = payload["error"].clone();
    payload.to_string()
}

pub(super) async fn stream(
    State(state): State<Arc<FileState>>,
    uri: Uri,
    Extension(permit): Extension<UploadPermit>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let params = FileParams::parse(&uri)?;
    let hint = validate_params(&params, state.runner.style, state.runner.family)?;
    validate_body(&state.runner.limits, &body)?;
    if params.export.format.is_some()
        || params.export.download.is_some()
        || params.export.segments.is_some()
        || params.export.max_chars_per_line.is_some()
        || params.export.max_words_per_line.is_some()
        || params.export.word_timestamps.is_some()
    {
        return Err(unsupported(
            "v4 SSE returns one final transcript event, not an export attachment",
        ));
    }
    let body = permit.retain(body);
    let stream = futures_util::stream::once(async move {
        let payload = match state
            .runner
            .run(body, hint, Arc::new(AtomicBool::new(false)))
            .await
        {
            Ok(result) => final_payload(result),
            Err(error) => error_payload(api_run_error(error, &state.runner)).await,
        };
        Ok::<_, Infallible>(Event::default().data(payload))
    });
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text(""))
        .into_response())
}

fn validate_openai_options(
    runner: &FileRunner,
    options: &OpenAITranscriptionOptions,
) -> Result<(), ApiError> {
    if options.model.as_deref() != Some(runner.family.model_id(runner.style).as_str()) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Requested model is not loaded",
            "variant_not_loaded",
        ));
    }
    if options.stream
        || options.response_format == OpenAIResponseFormat::VerboseJson
        || options.include_words
        || options.include_segments
    {
        return Err(unsupported(
            "v4 OpenAI route supports json, text, srt and vtt; use /v1/transcribe/stream for one final SSE event or /v1/transcribe for word metadata",
        ));
    }
    Ok(())
}

pub(super) async fn openai(
    State(state): State<Arc<FileState>>,
    Extension(permit): Extension<UploadPermit>,
    uri: Uri,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    match state.runner.family {
        FileFamily::MultilingualV2(_) => validate_multilingual_openai_query(&uri)?,
        FileFamily::V4Vad => validate_vad_openai_query(&uri)?,
        _ => {}
    }
    let req = parse_v4_openai_multipart(multipart).await?;
    validate_openai_options(&state.runner, &req.options)?;
    validate_body(&state.runner.limits, &req.file)?;
    let result = state
        .runner
        .run(
            permit.retain(req.file),
            state.runner.family.default_hint(),
            Arc::new(AtomicBool::new(false)),
        )
        .await
        .map_err(|e| api_run_error(e, &state.runner))?;
    Ok(render_openai_response(&result, &req.options))
}

pub(super) async fn file_disabled() -> ApiError {
    api_error(
        StatusCode::NOT_FOUND,
        "File transcription disabled",
        "file_disabled",
    )
}

fn discovery(state: &FileState) -> Value {
    let runner = &state.runner;
    let mut body = json!({
        "variant": runner.family.model_id(runner.style),
        "family": runner.family.name(),
        "head": runner.family.head().as_str(),
        "style": style_name(runner.style),
        "precision": "fp32",
        "version": env!("CARGO_PKG_VERSION"),
        "punctuation": false,
        "itn": false,
        "streaming": state.native_ws.is_some()
    });
    if let Some(ws) = &state.native_ws {
        body["native_v4"] = ws.capability();
    }
    if runner.decode.is_none() {
        body["mode"] = json!("streaming");
        body["file_transcription"] = json!(false);
    }
    if let Some(capability) = runner.file_vad_capability() {
        body["file_vad"] = capability;
    }
    body
}

pub(super) async fn health(State(state): State<Arc<FileState>>) -> Json<Value> {
    let mut body = discovery(&state);
    body["model"] = body["variant"].clone();
    body["status"] = json!("ok");
    Json(body)
}

pub(super) async fn models(State(state): State<Arc<FileState>>) -> Json<Value> {
    let mut body = discovery(&state);
    let runner = &state.runner;
    let (available, total) = capacity(&state);
    body["id"] = body["variant"].clone();
    body["name"] = json!(runner.family.display_name());
    body["encoder"] = json!("fp32");
    body["execution_provider"] = json!("cpu");
    body["diarization"] = json!(false);
    body["sample_rate"] = json!(16000);
    body["vocab_size"] = json!(runner.family.vocab_size(runner.style));
    body["pool_size"] = json!(total);
    body["pool_available"] = json!(available);
    if runner.decode.is_some() {
        body["mode"] = json!("full_context");
        body["max_audio_seconds"] = json!(runner.max_audio_seconds());
        body["supported_formats"] = json!(["wav", "mp3", "m4a", "ogg", "flac", "opus", "webm"]);
        body["supported_rates"] = json!([]);
    } else {
        body["supported_formats"] = json!(["pcm16"]);
        body["supported_rates"] = json!([16000]);
    }
    Json(body)
}

fn capacity(state: &FileState) -> (usize, usize) {
    match (&state.runner.decode, &state.native_ws) {
        (None, Some(ws)) => (
            ws.slots.available_permits(),
            gigastt_core::inference::v4::V4_STREAM_MAX_SESSIONS,
        ),
        _ => (state.runner.slot.available_permits(), 1),
    }
}

pub(super) async fn ready(State(state): State<Arc<FileState>>) -> Response {
    let (available, total) = capacity(&state);
    ReadinessResponse::for_pool(available, total, state.runner.shutdown.is_cancelled())
}

pub(super) async fn native_websocket(
    State(state): State<Arc<FileState>>,
    uri: Uri,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    match &state.native_ws {
        Some(native) => native.clone().upgrade(ws, uri, &headers),
        None => ws_unsupported().await.into_response(),
    }
}

pub(super) async fn ws_unsupported() -> ApiError {
    api_error(
        StatusCode::CONFLICT,
        "v4 file profile does not support native WebSocket streaming",
        "streaming_unsupported",
    )
}

pub(super) async fn reload_unsupported() -> ApiError {
    api_error(
        StatusCode::CONFLICT,
        "v4 file profile does not support hot reload",
        "reload_unsupported",
    )
}
