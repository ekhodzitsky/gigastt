//! Explicit full-context file server; legacy interactive Engine is not involved.
use super::{
    error::{ApiError, api_error, api_inference_timeout_error, api_timeout_error},
    export::{ExportParams, render_export_response},
    state::JobServerState,
    transcribe::TranscribeResponse,
};
use crate::server::{
    RuntimeLimits, ServerConfig, config,
    jobs::{InMemoryJobStore, JobExecution, JobQueue, JobStatus, JobStore},
    metrics, middleware, rate_limit,
    upload::{UploadAdmission, UploadPermit},
    ws::native_v4::{NativeState, NativeV4Streaming},
};
use anyhow::Context;
use axum::{
    Extension, Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Multipart, Path, Query, State, ws::WebSocketUpgrade},
    http::{HeaderMap, StatusCode, Uri},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use gigastt_core::{
    error::GigasttError,
    inference::{
        TranscribeResult, TranscriptSegment,
        v4::{
            GIGAAM_VAD_MAX_INPUT_SECONDS, GigaamVad, LanguageHint, MultilingualV2Engine,
            V4CtcEngine, V4CtcTranscription, V4Engine, V4Transcription,
        },
    },
    model::{PackHead, TranscriptStyle, ctc_classes},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::Semaphore;
use tokio_util::{
    sync::CancellationToken,
    task::{AbortOnDropHandle, TaskTracker},
};

/// The legacy response envelope is a transport shape, not a legacy inference
/// path. Preserve the complete SentencePiece text and author word groups.
pub fn v4_result(result: V4Transcription) -> TranscribeResult {
    TranscribeResult {
        text: result.text,
        words: result.words,
        duration_s: result.duration_s,
        confidence: result.confidence,
    }
}

/// Preserve CTC's literal output while using the existing file response envelope.
pub fn v4_ctc_result(result: V4CtcTranscription) -> TranscribeResult {
    TranscribeResult {
        text: result.text,
        words: result.words,
        duration_s: result.duration_s,
        confidence: result.confidence,
    }
}

type NativeRun = Arc<
    dyn Fn(Bytes, Option<f64>, LanguageHint, &AtomicBool) -> Result<TranscribeResult, GigasttError>
        + Send
        + Sync,
>;
#[derive(Clone)]
struct FileRunner {
    decode: NativeRun,
    style: TranscriptStyle,
    family: FileFamily,
    job_store: Option<Arc<InMemoryJobStore>>,
    slot: Arc<Semaphore>,
    limits: Arc<RuntimeLimits>,
    shutdown: CancellationToken,
    tracker: TaskTracker,
}
struct FileState {
    runner: FileRunner,
    jobs: Option<JobServerState>,
    native_ws: Option<Arc<NativeState>>,
}

#[derive(Debug, Clone, Copy)]
enum FileFamily {
    V4,
    V4Vad,
    V4Ctc,
    MultilingualV2(LanguageHint),
}

impl FileFamily {
    const fn name(self) -> &'static str {
        match self {
            Self::V4 | Self::V4Vad | Self::V4Ctc => "gigaam_v4",
            Self::MultilingualV2(_) => "gigaam_multilingual_v2",
        }
    }

    const fn head(self) -> PackHead {
        match self {
            Self::V4Ctc => PackHead::Ctc,
            _ => PackHead::Rnnt,
        }
    }

    const fn display_name(self) -> &'static str {
        match self {
            Self::V4 | Self::V4Vad => "GigaAM v4 RNNT FP32",
            Self::V4Ctc => "GigaAM v4 CTC FP32",
            Self::MultilingualV2(_) => "GigaAM Multilingual-v2 RNNT FP32",
        }
    }

    const fn vocab_size(self, style: TranscriptStyle) -> usize {
        match self {
            Self::V4 | Self::V4Vad => 1025,
            Self::V4Ctc => ctc_classes(style),
            Self::MultilingualV2(_) => {
                gigastt_core::model::multilingual_v2_abi(style).vocabulary_pieces + 1
            }
        }
    }

    fn default_hint(self) -> LanguageHint {
        match self {
            Self::V4 | Self::V4Vad | Self::V4Ctc => LanguageHint::default(),
            Self::MultilingualV2(hint) => hint,
        }
    }

    const fn audio_ceiling(self) -> u64 {
        match self {
            Self::V4Vad => GIGAAM_VAD_MAX_INPUT_SECONDS,
            _ => 30,
        }
    }

    fn model_id(self, style: TranscriptStyle) -> String {
        let family = self.name().replace('_', "-");
        format!("{family}-{}-{}-fp32", self.head().as_str(), style.as_str())
    }
}
fn style_name(style: TranscriptStyle) -> &'static str {
    style.as_str()
}

#[derive(Default, Deserialize)]
struct FileSelectors {
    model_family: Option<String>,
    model_head: Option<String>,
    transcript_style: Option<String>,
    model_precision: Option<String>,
    language: Option<String>,
    language_hint: Option<String>,
    prompt: Option<String>,
}
#[derive(Default)]
struct FileParams {
    export: ExportParams,
    selector: FileSelectors,
    unknown: bool,
}
impl FileParams {
    fn parse(uri: &axum::http::Uri) -> Result<Self, ApiError> {
        let error = |_| {
            api_error(
                StatusCode::BAD_REQUEST,
                "Invalid v4 query options",
                "invalid_query",
            )
        };
        let Query(export) = Query::<ExportParams>::try_from_uri(uri).map_err(error)?;
        let Query(selector) = Query::<FileSelectors>::try_from_uri(uri).map_err(error)?;
        let Query(raw) = Query::<std::collections::BTreeMap<String, String>>::try_from_uri(uri)
            .map_err(error)?;
        let unknown = raw.keys().any(|k| {
            !matches!(
                k.as_str(),
                "model_family"
                    | "model_head"
                    | "transcript_style"
                    | "model_precision"
                    | "language"
                    | "language_hint"
                    | "prompt"
                    | "format"
                    | "download"
                    | "max_chars_per_line"
                    | "max_words_per_line"
                    | "word_timestamps"
                    | "segments"
                    | "punctuation"
                    | "itn"
                    | "vad"
                    | "hotwords"
                    | "hotwords_boost"
                    | "variant"
                    | "channels"
                    | "diarization"
                    | "codec"
                    | "sample_rate"
            )
        });
        Ok(Self {
            export,
            selector,
            unknown,
        })
    }
}
fn unsupported(message: &str) -> ApiError {
    api_error(StatusCode::BAD_REQUEST, message, "unsupported_v4_option")
}
fn validate_params(
    params: &FileParams,
    style: TranscriptStyle,
    family: FileFamily,
) -> Result<LanguageHint, ApiError> {
    let e = &params.export;
    if params
        .selector
        .model_family
        .as_deref()
        .is_some_and(|x| x != family.name())
        || params
            .selector
            .model_head
            .as_deref()
            .is_some_and(|x| x != family.head().as_str())
        || params
            .selector
            .transcript_style
            .as_deref()
            .is_some_and(|x| x != style_name(style))
        || params
            .selector
            .model_precision
            .as_deref()
            .is_some_and(|x| x != "fp32")
        || e.variant
            .as_deref()
            .is_some_and(|x| x != family.model_id(style))
    {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Requested model profile is not loaded",
            "variant_not_loaded",
        ));
    }
    if matches!(family, FileFamily::V4Vad) && e.vad.is_some() {
        return Err(unsupported(
            "File VAD is configured on the server. Omit per-request VAD options.",
        ));
    }
    if e.punctuation == Some(true)
        || e.itn == Some(true)
        || e.vad == Some(true)
        || e.diarization == Some(true)
        || e.hotwords.is_some()
        || e.hotwords_boost.is_some()
        || e.channels.as_deref().is_some_and(|x| x != "mono")
        || e.codec.is_some()
        || e.sample_rate.is_some()
        || params.selector.language.is_some()
        || !matches!(family, FileFamily::MultilingualV2(_))
            && params.selector.language_hint.is_some()
        || params.selector.prompt.is_some()
        || params.unknown
    {
        return Err(unsupported(
            "v4 requires full-context mono file input without extra normalization, unsupported request options, hotwords, diarization, VAD, split channels or headerless codecs",
        ));
    }
    if let Some(f) = &e.format {
        use std::str::FromStr;
        gigastt_core::export::ExportFormat::from_str(f).map_err(|_| {
            api_error(
                StatusCode::BAD_REQUEST,
                "Invalid export format",
                "invalid_format",
            )
        })?;
    }
    params.selector.language_hint.as_deref().map_or_else(
        || Ok(family.default_hint()),
        |hint| {
            hint.parse().map_err(|_| {
                api_error(
                    StatusCode::BAD_REQUEST,
                    "Invalid Multilingual-v2 language hint",
                    "invalid_language_hint",
                )
            })
        },
    )
}
fn validate_body(limits: &RuntimeLimits, body: &Bytes) -> Result<(), ApiError> {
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
            "Request body exceeds configured size limit",
            "payload_too_large",
        ));
    }
    Ok(())
}

#[derive(Debug)]
enum RunError {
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
fn api_run_error(error: RunError, runner: &FileRunner) -> ApiError {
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
    fn max_audio_seconds(&self) -> f64 {
        let ceiling = self.family.audio_ceiling() as f64;
        self.limits
            .max_audio_secs_opt()
            .unwrap_or(ceiling)
            .min(ceiling)
    }

    fn file_vad_capability(&self) -> Option<serde_json::Value> {
        matches!(self.family, FileFamily::V4Vad)
            .then(|| json!({"type": "gigaam", "max_audio_seconds": self.max_audio_seconds()}))
    }

    async fn run(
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
        let decode = self.decode.clone();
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
async fn transcribe(
    State(state): State<Arc<FileState>>,
    uri: axum::http::Uri,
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
async fn stream(
    State(state): State<Arc<FileState>>,
    uri: axum::http::Uri,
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
            Ok(result) => {
                let mut seg = TranscriptSegment::empty_final();
                seg.text = result.text;
                seg.committed = seg.text.clone();
                seg.words = result.words;
                seg.confidence = result.confidence;
                super::stream::sse_data_payload(&Ok(seg))
            }
            Err(error) => {
                let response = api_run_error(error, &state.runner).into_response();
                let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
                    .await
                    .unwrap_or_default();
                let mut payload: serde_json::Value = serde_json::from_slice(&bytes)
                    .unwrap_or_else(|_| json!({"error":"Transcription failed","code":"internal"}));
                payload["type"] = json!("error");
                payload["message"] = payload["error"].clone();
                payload.to_string()
            }
        };
        Ok::<_, Infallible>(Event::default().data(payload))
    });
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text(""))
        .into_response())
}
fn validate_multilingual_openai_query(uri: &axum::http::Uri) -> Result<(), ApiError> {
    let Query(pairs) = Query::<Vec<(String, String)>>::try_from_uri(uri).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "Invalid Multilingual-v2 OpenAI query options",
            "invalid_query",
        )
    })?;
    if pairs
        .iter()
        .any(|(key, _)| matches!(key.as_str(), "language" | "language_hint"))
    {
        return Err(unsupported(
            "Multilingual-v2 OpenAI uses the server language hint; use /v1/transcribe for per-request hints",
        ));
    }
    Ok(())
}

fn validate_vad_openai_query(uri: &Uri) -> Result<(), ApiError> {
    let Query(pairs) = Query::<Vec<(String, String)>>::try_from_uri(uri).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "Invalid v4 query options",
            "invalid_query",
        )
    })?;
    if pairs
        .iter()
        .any(|(key, _)| matches!(key.as_str(), "vad" | "file_vad"))
    {
        return Err(unsupported(
            "File VAD is configured on the server. Omit per-request VAD options.",
        ));
    }
    Ok(())
}

async fn openai(
    State(state): State<Arc<FileState>>,
    Extension(permit): Extension<UploadPermit>,
    uri: axum::http::Uri,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    match state.runner.family {
        FileFamily::MultilingualV2(_) => validate_multilingual_openai_query(&uri)?,
        FileFamily::V4Vad => validate_vad_openai_query(&uri)?,
        _ => {}
    }
    let req = crate::server::openai::parse_v4_openai_multipart(multipart).await?;
    if req.options.model.as_deref()
        != Some(state.runner.family.model_id(state.runner.style).as_str())
    {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Requested model is not loaded",
            "variant_not_loaded",
        ));
    }
    if req.options.stream
        || req.options.response_format == crate::server::openai::OpenAIResponseFormat::VerboseJson
        || req.options.include_words
        || req.options.include_segments
    {
        return Err(unsupported(
            "v4 OpenAI route supports json, text, srt and vtt; use /v1/transcribe/stream for one final SSE event or /v1/transcribe for word metadata",
        ));
    }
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
    Ok(crate::server::openai::render_openai_response(
        &result,
        &req.options,
    ))
}

impl JobExecution for FileRunner {
    async fn execute(
        &self,
        id: &str,
        store: Arc<dyn JobStore>,
        body: Bytes,
        params: ExportParams,
    ) -> anyhow::Result<TranscribeResult> {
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
async fn submit_job(
    State(state): State<Arc<FileState>>,
    uri: axum::http::Uri,
    body: Bytes,
) -> Result<Response, ApiError> {
    let params = FileParams::parse(&uri)?;
    let hint = validate_params(&params, state.runner.style, state.runner.family)?;
    let jobs = require_jobs(&state)?;
    let limits = &state.runner.limits;
    if matches!(state.runner.family, FileFamily::MultilingualV2(_)) {
        let store = state.runner.job_store.as_ref().ok_or_else(|| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to enqueue job",
                "internal",
            )
        })?;
        super::jobs_api::submit_job_for_using(jobs, limits, params.export, body, |job| async move {
            store.create_with_language_hint(job, hint)
        })
        .await
    } else {
        super::jobs_api::submit_job_for(jobs, limits, params.export, body).await
    }
}
async fn job_status(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    super::jobs_api::get_job_for(require_jobs(&state)?, id).await
}
async fn job_result(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    super::jobs_api::get_job_result_for(require_jobs(&state)?, id).await
}
async fn job_cancel(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    super::jobs_api::cancel_job_for(require_jobs(&state)?, id).await
}
async fn job_events(
    State(state): State<Arc<FileState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    Ok(super::jobs_api::job_events_for(require_jobs(&state)?, id)
        .await?
        .into_response())
}

async fn health(State(state): State<Arc<FileState>>) -> Json<serde_json::Value> {
    let mut body = json!({"status":"ok","model":state.runner.family.model_id(state.runner.style),"variant":state.runner.family.model_id(state.runner.style),"family":state.runner.family.name(),"head":state.runner.family.head().as_str(),"style":style_name(state.runner.style),"precision":"fp32","version":env!("CARGO_PKG_VERSION"),"punctuation":false,"itn":false,"streaming":state.native_ws.is_some()});
    if let Some(ws) = &state.native_ws {
        body["native_v4"] = json!(ws.capability());
    }
    if let Some(capability) = state.runner.file_vad_capability() {
        body["file_vad"] = capability;
    }
    Json(body)
}
async fn models(State(state): State<Arc<FileState>>) -> Json<serde_json::Value> {
    let mut body = json!({"id":state.runner.family.model_id(state.runner.style),"name":state.runner.family.display_name(),"variant":state.runner.family.model_id(state.runner.style),"family":state.runner.family.name(),"head":state.runner.family.head().as_str(),"style":style_name(state.runner.style),"precision":"fp32","encoder":"fp32","mode":"full_context","version":env!("CARGO_PKG_VERSION"),"sample_rate":16000,"vocab_size":state.runner.family.vocab_size(state.runner.style),"pool_size":1,"pool_available":state.runner.slot.available_permits(),"max_audio_seconds":state.runner.max_audio_seconds(),"supported_formats":["wav","mp3","m4a","ogg","flac","opus","webm"],"supported_rates":[],"punctuation":false,"itn":false,"diarization":false,"execution_provider":"cpu","streaming":state.native_ws.is_some()});
    if let Some(ws) = &state.native_ws {
        body["native_v4"] = json!(ws.capability());
    }
    if let Some(capability) = state.runner.file_vad_capability() {
        body["file_vad"] = capability;
    }
    Json(body)
}
async fn ready(State(state): State<Arc<FileState>>) -> Response {
    let available = if state.runner.shutdown.is_cancelled() {
        0
    } else {
        state.runner.slot.available_permits()
    };
    let reason = if state.runner.shutdown.is_cancelled() {
        Some("shutting_down")
    } else if available == 0 {
        Some("pool_exhausted")
    } else {
        None
    };
    (
        if reason.is_none() {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(super::ReadinessResponse {
            status: if reason.is_none() {
                "ready"
            } else {
                "not_ready"
            }
            .into(),
            pool_available: available,
            pool_total: 1,
            reason: reason.map(str::to_owned),
        }),
    )
        .into_response()
}
async fn native_websocket(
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
async fn ws_unsupported() -> ApiError {
    api_error(
        StatusCode::CONFLICT,
        "v4 file profile does not support native WebSocket streaming",
        "streaming_unsupported",
    )
}
async fn reload_unsupported() -> ApiError {
    api_error(
        StatusCode::CONFLICT,
        "v4 file profile does not support hot reload",
        "reload_unsupported",
    )
}

/// Start an explicit, full-context v4 file-only server. No warmup, download,
/// model hot reload, legacy Engine, or automatic streaming fallback.
pub async fn run_v4_files(
    engine: V4Engine,
    style: TranscriptStyle,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_v4_files_with_streaming(engine, style, config, None, shutdown).await
}

/// Start the v4 file profile with an optional, explicitly verified native WS pack.
pub async fn run_v4_files_with_streaming(
    engine: V4Engine,
    style: TranscriptStyle,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    serve_file_profile(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, Some(flag), limit)
                .map(v4_result)
        }),
        style,
        FileFamily::V4,
        config,
        streaming,
        shutdown,
    )
    .await
}

/// Start raw v4 RNNT server files with the verified GigaAM VAD sidecar.
/// The optional native WebSocket runs its separately verified streaming pack.
pub async fn run_v4_files_with_gigaam_vad(
    engine: V4Engine,
    vad: GigaamVad,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    serve_file_profile(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_gigaam_vad(body, &vad, Some(flag), limit)
                .map(|result| result.transcript)
        }),
        TranscriptStyle::Raw,
        FileFamily::V4Vad,
        config,
        streaming,
        shutdown,
    )
    .await
}

pub async fn run_v4_ctc_files(
    engine: V4CtcEngine,
    style: TranscriptStyle,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_v4_ctc_files_with_streaming(engine, style, config, None, shutdown).await
}

/// Start the explicit CTC file server with its own independently verified native pack.
pub async fn run_v4_ctc_files_with_streaming(
    engine: V4CtcEngine,
    style: TranscriptStyle,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    serve_file_profile(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, Some(flag), limit)
                .map(v4_ctc_result)
        }),
        style,
        FileFamily::V4Ctc,
        config,
        streaming,
        shutdown,
    )
    .await
}

/// Start an explicit Multilingual-v2 full-context file server. REST/SSE/job
/// queries may override the typed startup hint for that request only.
pub async fn run_multilingual_v2_files(
    engine: MultilingualV2Engine,
    style: TranscriptStyle,
    default_hint: LanguageHint,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_multilingual_v2_files_with_streaming(engine, style, default_hint, config, None, shutdown)
        .await
}

/// Explicit Multilingual-v2 file profile with a separately verified same-family native streaming pack.
pub async fn run_multilingual_v2_files_with_streaming(
    engine: MultilingualV2Engine,
    style: TranscriptStyle,
    default_hint: LanguageHint,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    serve_file_profile(
        Arc::new(move |body, limit, hint, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, hint, Some(flag), limit)
                .map(v4_result)
        }),
        style,
        FileFamily::MultilingualV2(default_hint),
        config,
        streaming,
        shutdown,
    )
    .await
}

async fn serve_file_profile(
    decode: NativeRun,
    style: TranscriptStyle,
    family: FileFamily,
    mut config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    let ceiling = family.audio_ceiling();
    anyhow::ensure!(
        config.config_path.is_none()
            && config.batch_pool_size == 0
            && config.limits.max_audio_secs <= ceiling,
        "v4 requires an audio limit no greater than {ceiling} seconds, without config reload or a separate batch pool"
    );
    anyhow::ensure!(
        !config.metrics_enabled || config.metrics_listen.ip().is_loopback(),
        "v4 metrics listener requires a loopback address"
    );
    anyhow::ensure!(
        streaming
            .as_ref()
            .is_none_or(|stream| stream.family() == family.name() && stream.head()==family.head()),
        "native streaming pack family and head must match the file profile"
    );
    config.limits.normalize_pool_checkout_timeout();
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    // Bind both sockets before starting any jobs or listeners. A failed metrics
    // bind must not leave a partially started recognition server.
    let metrics_listener = if config.metrics_enabled {
        let listener = tokio::net::TcpListener::bind(config.metrics_listen)
            .await
            .with_context(|| {
                format!(
                    "Failed to bind metrics listener on {}",
                    config.metrics_listen
                )
            })?;
        let registry = metrics::register_http_metrics();
        if streaming.is_some() {
            metrics::register_ws_metrics(&registry);
            registry.gauge_set(metrics::WS_ACTIVE_CONNECTIONS, &[], 0);
        }
        Some((listener, Arc::new(registry)))
    } else {
        None
    };
    let metrics_registry = metrics_listener
        .as_ref()
        .map(|(_, registry)| registry.clone());
    let shutdown_root = CancellationToken::new();
    let _shutdown_guard = shutdown_root.clone().drop_guard();
    let tracker = TaskTracker::new();
    let job_store = config
        .limits
        .jobs_enabled
        .then(|| Arc::new(InMemoryJobStore::new(config.limits.clone())));
    let runner = FileRunner {
        decode,
        style,
        family,
        job_store: job_store.clone(),
        slot: Arc::new(Semaphore::new(1)),
        limits: Arc::new(config.limits.clone()),
        shutdown: shutdown_root.clone(),
        tracker: tracker.clone(),
    };
    let jobs = if let Some(store) = job_store {
        let store: Arc<dyn JobStore> = store;
        let queue = JobQueue::new(store.clone(), 1, 0, shutdown_root.clone());
        queue.spawn(runner.clone(), &tracker);
        Some(JobServerState { store, queue })
    } else {
        None
    };
    let native_ws = streaming.map(|pack| {
        Arc::new(NativeState::new(
            pack,
            style,
            runner.limits.clone(),
            shutdown_root.clone(),
            tracker.clone(),
            metrics_registry.clone(),
        ))
    });
    let stream_enabled = native_ws.is_some();
    let state = Arc::new(FileState {
        runner,
        jobs: jobs.clone(),
        native_ws,
    });
    let mut protected = Router::new()
        .route(
            "/v1/models",
            get(models).options(|| async { StatusCode::NO_CONTENT }),
        )
        .route(
            "/v1/transcribe",
            post(transcribe).options(|| async { StatusCode::NO_CONTENT }),
        )
        .route(
            "/v1/transcribe/stream",
            post(stream).options(|| async { StatusCode::NO_CONTENT }),
        )
        .route(
            "/v1/audio/transcriptions",
            post(openai).options(|| async { StatusCode::NO_CONTENT }),
        )
        .route(
            "/v1/admin/reload",
            post(reload_unsupported).options(|| async { StatusCode::NO_CONTENT }),
        );
    protected = if stream_enabled {
        protected.route(
            "/v1/ws",
            get(native_websocket).options(|| async { StatusCode::NO_CONTENT }),
        )
    } else {
        protected.route(
            "/v1/ws",
            get(ws_unsupported).options(|| async { StatusCode::NO_CONTENT }),
        )
    };
    if jobs.is_some() {
        protected = protected
            .route(
                "/v1/jobs",
                post(submit_job).options(|| async { StatusCode::NO_CONTENT }),
            )
            .route(
                "/v1/jobs/{id}",
                get(job_status)
                    .delete(job_cancel)
                    .options(|| async { StatusCode::NO_CONTENT }),
            )
            .route(
                "/v1/jobs/{id}/result",
                get(job_result).options(|| async { StatusCode::NO_CONTENT }),
            )
            .route("/v1/jobs/{id}/events", get(job_events));
    }
    protected = protected.route_layer(axum::middleware::from_fn_with_state(
        UploadAdmission::new(1, config::pool_retry_after_secs(&config.limits)),
        crate::server::upload::admit,
    ));
    if config.limits.rate_limit_per_minute > 0 {
        let limiter = Arc::new(rate_limit::RateLimiter::new(
            config.limits.rate_limit_per_minute,
            config.limits.rate_limit_burst,
        ));
        let evict = limiter.clone();
        let cancel = shutdown_root.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {_=cancel.cancelled()=>break,_=tokio::time::sleep(Duration::from_secs(60))=>evict.evict_stale(Duration::from_secs(300))}
            }
        });
        let trust = config.trust_proxy;
        let layer_metrics = metrics_registry.clone();
        protected =
            protected.layer(axum::middleware::from_fn(move |req, next| {
                let limiter = limiter.clone();
                let registry = layer_metrics.clone();
                async move {
                    rate_limit::rate_limit_middleware(limiter, trust, registry, req, next).await
                }
            }));
    }
    let policy = Arc::new(config.origin_policy);
    let mut app = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .merge(protected)
        .layer(DefaultBodyLimit::max(config.limits.body_limit_bytes))
        .layer(axum::middleware::from_fn(move |req, next| {
            let p = policy.clone();
            async move { middleware::origin_middleware(p, req, next).await }
        }))
        .layer(axum::middleware::from_fn(middleware::request_id_middleware))
        .with_state(state.clone());
    if let Some(registry) = metrics_registry {
        // Outer accounting also observes the HTTP responses rejected by the
        // rate limiter or upload admission.
        app = app.layer(axum::middleware::from_fn_with_state(
            registry,
            middleware::http_request_metrics,
        ));
    }
    let metrics_server = metrics_listener.map(|(listener, registry)| {
        async fn scrape(State(registry): State<Arc<metrics::MetricsRegistry>>) -> Response {
            metrics::prometheus_response(&registry)
        }

        let app = Router::new()
            .route("/metrics", get(scrape))
            .with_state(registry);
        let cancel = shutdown_root.clone();
        tracing::info!(
            "Prometheus metrics: http://{}/metrics",
            config.metrics_listen
        );
        AbortOnDropHandle::new(tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(cancel.cancelled_owned())
                .await
        }))
    });
    tracing::info!(
        "gigastt v4 server listening on http://{addr}, file style {}, native WebSocket {stream_enabled}",
        style_name(style)
    );
    let stop = shutdown_root.clone();
    let slot = state.runner.slot.clone();
    let server_result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        crate::server::listen::wait_for_shutdown(shutdown).await;
        stop.cancel();
        slot.close();
        if let Some(jobs) = jobs {
            jobs.queue.cancel_all_queued().await;
        }
    })
    .await;
    shutdown_root.cancel();
    tracker.close();
    let drain = Duration::from_secs(config.limits.shutdown_drain_secs.max(1));
    if tokio::time::timeout(drain, tracker.wait()).await.is_err() {
        tracing::warn!("v4 file server drain timeout; native work may still be finishing");
    }
    if let Some(mut handle) = metrics_server {
        match tokio::time::timeout(drain, &mut handle).await {
            Ok(result) => result??,
            Err(_) => {
                tracing::warn!("v4 metrics listener drain timeout");
                handle.abort();
                let _ = handle.await;
            }
        }
    }
    server_result?;
    Ok(())
}

#[cfg(test)]
mod native_metrics_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_ctc_selectors_reject_rnnt_and_unsupported_decoding() {
        let parse =
            |q: &str| FileParams::parse(&format!("/v1/transcribe?{q}").parse().unwrap()).unwrap();
        let profile = FileFamily::V4Ctc;
        let style = TranscriptStyle::E2e;
        assert_eq!(profile.model_id(style), "gigaam-v4-ctc-e2e-fp32");
        assert_eq!(profile.vocab_size(style), 146);
        assert!(
            validate_params(
                &parse("model_head=ctc&transcript_style=e2e&variant=gigaam-v4-ctc-e2e-fp32"),
                style,
                profile
            )
            .is_ok()
        );
        for q in [
            "model_head=rnnt",
            "variant=gigaam-v4-rnnt-e2e-fp32",
            "beam_size=8",
            "hotwords=foo",
            "language_hint=ru",
            "model_family=gigaam_multilingual_v2",
        ] {
            assert!(validate_params(&parse(q), style, profile).is_err(), "{q}");
        }
    }

    #[test]
    fn test_v4_query_profile_and_unsupported_options() {
        let parse =
            |q: &str| FileParams::parse(&format!("/v1/transcribe?{q}").parse().unwrap()).unwrap();
        let p = parse(
            "model_family=gigaam_v4&model_head=rnnt&transcript_style=raw&model_precision=fp32&format=json&segments=true&punctuation=false",
        );
        assert!(validate_params(&p, TranscriptStyle::Raw, FileFamily::V4).is_ok());
        assert_eq!(p.export.segments, Some(true));
        assert_eq!(p.export.punctuation, Some(false));
        for query in [
            "language=ru",
            "hotwords=foo",
            "vad=true",
            "diarization=true",
            "itn=true",
            "channels=split",
            "codec=pcmu",
            "unknown_option=yes",
            "model_precision=int8",
            "transcript_style=e2e",
            "variant=rnnt",
        ] {
            assert!(
                validate_params(&parse(query), TranscriptStyle::Raw, FileFamily::V4).is_err(),
                "{query}"
            );
        }
    }

    #[test]
    fn test_multilingual_query_hint_is_scoped_and_validated() {
        let parse =
            |q: &str| FileParams::parse(&format!("/v1/transcribe?{q}").parse().unwrap()).unwrap();
        let default: LanguageHint = "ru".parse().unwrap();
        let family = FileFamily::MultilingualV2(default);
        assert_eq!(
            validate_params(&parse(""), TranscriptStyle::Raw, family).unwrap(),
            default
        );
        assert_eq!(
            validate_params(
                &parse("language_hint=kk-kz-en"),
                TranscriptStyle::Raw,
                family
            )
            .unwrap(),
            "kk-kz-en".parse().unwrap()
        );
        for query in [
            "language_hint=zz",
            "language=ru",
            "beam=4",
            "hotwords=test",
            "model_family=gigaam_v4",
        ] {
            assert!(
                validate_params(&parse(query), TranscriptStyle::Raw, family).is_err(),
                "{query}"
            );
        }
        assert!(
            validate_params(
                &parse("language_hint=en"),
                TranscriptStyle::Raw,
                FileFamily::V4
            )
            .is_err()
        );
    }

    #[test]
    fn test_multilingual_openai_query_does_not_silently_drop_language() {
        for path in [
            "/v1/audio/transcriptions?language=ru",
            "/v1/audio/transcriptions?language_hint=kk",
        ] {
            assert!(validate_multilingual_openai_query(&path.parse().unwrap()).is_err());
        }
        assert!(
            validate_multilingual_openai_query(&"/v1/audio/transcriptions".parse().unwrap())
                .is_ok()
        );
    }

    #[tokio::test]
    async fn test_multilingual_job_uses_submission_hint_not_server_default() {
        let store = Arc::new(InMemoryJobStore::new(RuntimeLimits::default()));
        let default: LanguageHint = "ru".parse().unwrap();
        let expected: LanguageHint = "kk".parse().unwrap();
        let mut runner = fake_runner(Arc::new(move |body, _, hint, _| {
            assert_eq!(body, Bytes::from_static(b"fixture"));
            assert_eq!(hint, expected);
            Ok(TranscribeResult {
                text: "test".into(),
                words: vec![],
                duration_s: 1.0,
                confidence: None,
            })
        }));
        runner.family = FileFamily::MultilingualV2(default);
        runner.job_store = Some(store.clone());
        let jobs = JobServerState {
            store: store.clone(),
            queue: JobQueue::new(store.clone(), 1, 0, CancellationToken::new()),
        };
        let state = Arc::new(FileState {
            runner,
            jobs: Some(jobs),
            native_ws: None,
        });
        let rejected = submit_job(
            State(state.clone()),
            "/v1/jobs?language_hint=zz".parse().unwrap(),
            Bytes::from_static(b"fixture"),
        )
        .await;
        assert!(rejected.is_err());
        assert!(store.next_queued().await.unwrap().is_none());
        let response = submit_job(
            State(state.clone()),
            "/v1/jobs?language_hint=kz".parse().unwrap(),
            Bytes::from_static(b"fixture"),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let id = store.next_queued().await.unwrap().unwrap();
        assert_eq!(store.language_hint(&id), Some(expected));
        assert_eq!(
            store
                .transition(&id, crate::server::jobs::JobTransition::Start)
                .await
                .unwrap(),
            crate::server::jobs::TransitionOutcome::Applied
        );
        let job = store.get(&id).await.unwrap().unwrap();
        let result = state
            .runner
            .execute(&id, store, job.body, job.params)
            .await
            .unwrap();
        assert_eq!(result.text, "test");
    }

    struct ReleaseOnDrop(Arc<AtomicBool>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    fn fake_runner(decode: NativeRun) -> FileRunner {
        FileRunner {
            decode,
            style: TranscriptStyle::Raw,
            family: FileFamily::V4,
            job_store: None,
            slot: Arc::new(Semaphore::new(1)),
            limits: Arc::new(RuntimeLimits::default()),
            shutdown: CancellationToken::new(),
            tracker: TaskTracker::new(),
        }
    }

    fn metrics_test_decode() -> NativeRun {
        Arc::new(|_, _, _, _| {
            Ok(TranscribeResult {
                text: "speech".into(),
                words: vec![],
                duration_s: 1.0,
                confidence: None,
            })
        })
    }

    #[tokio::test]
    async fn test_v4_metrics_are_opt_in_and_separate() {
        for (enabled, rate_limited) in [(false, false), (true, false), (true, true)] {
            let primary_probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let primary = primary_probe.local_addr().unwrap();
            let metrics_probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let metrics_addr = metrics_probe.local_addr().unwrap();
            let mut config = ServerConfig::local(primary.port());
            config.metrics_enabled = enabled;
            config.metrics_listen = metrics_addr;
            config.limits.rate_limit_per_minute = u32::from(rate_limited);
            config.limits.rate_limit_burst = 1;
            drop(primary_probe);
            // When disabled, even an occupied configured metrics port must not prevent startup.
            let occupied = if enabled {
                drop(metrics_probe);
                None
            } else {
                Some(metrics_probe)
            };
            let (stop, shutdown) = tokio::sync::oneshot::channel();
            let server = tokio::spawn(serve_file_profile(
                metrics_test_decode(),
                TranscriptStyle::Raw,
                FileFamily::V4,
                config,
                None,
                Some(shutdown),
            ));
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap();
            let url = |path: &str| format!("http://{primary}{path}");
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    assert!(!server.is_finished(), "server failed before readiness");
                    if client.get(url("/ready")).send().await.is_ok() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            if !rate_limited {
                assert_eq!(
                    client.get(url("/metrics")).send().await.unwrap().status(),
                    StatusCode::NOT_FOUND
                );
            }
            assert_eq!(
                client.get(url("/v1/models")).send().await.unwrap().status(),
                StatusCode::OK
            );
            assert_eq!(
                client.get(url("/v1/models")).send().await.unwrap().status(),
                if rate_limited {
                    StatusCode::TOO_MANY_REQUESTS
                } else {
                    StatusCode::OK
                }
            );
            if enabled {
                if !rate_limited {
                    for method in ["X-FIXTURE-A", "X-FIXTURE-B"] {
                        assert_eq!(
                            client
                                .request(method.parse().unwrap(), url("/v1/models"))
                                .send()
                                .await
                                .unwrap()
                                .status(),
                            StatusCode::METHOD_NOT_ALLOWED
                        );
                    }
                }
                let scrape = format!("http://{metrics_addr}/metrics");
                for _ in 0..2 {
                    let response = client.get(&scrape).send().await.unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    assert_eq!(
                        response.headers()[axum::http::header::CONTENT_TYPE],
                        "text/plain; version=0.0.4; charset=utf-8"
                    );
                    let body = response.text().await.unwrap();
                    let successes = if rate_limited { 1 } else { 2 };
                    assert!(body.contains(&format!(
                        r#"gigastt_http_requests_total{{method="GET",path="/v1/models",status="200"}} {successes}"#
                    )));
                    if rate_limited {
                        assert!(body.contains(
                            r#"gigastt_http_requests_total{method="GET",path="/v1/models",status="429"} 1"#
                        ));
                        assert!(body.contains("gigastt_rate_limit_rejections_total 1"));
                    } else {
                        assert!(body.contains(
                            r#"gigastt_http_requests_total{method="other",path="/v1/models",status="405"} 2"#
                        ));
                        assert!(!body.contains("X-FIXTURE"));
                    }
                    assert!(body.contains(
                        r#"gigastt_http_request_duration_seconds_count{method="GET",path="/v1/models"} 2"#
                    ));
                    assert!(!body.contains("gigastt_pool_"));
                    assert!(!body.contains("gigastt_inference_"));
                    assert!(!body.contains("gigastt_ws_active_connections"));
                    assert!(!body.contains(r#"path="/metrics",status="200""#));
                }
            }
            stop.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(5), server)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            drop(occupied);
            // The server owns and releases the metrics socket, including on shutdown.
            tokio::net::TcpListener::bind(metrics_addr).await.unwrap();
        }
    }

    #[tokio::test]
    async fn test_v4_metrics_reject_nonloopback_and_bind_failure() {
        let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        for (addr, expected) in [
            ("0.0.0.0:0".parse().unwrap(), "loopback"),
            (
                occupied.local_addr().unwrap(),
                "Failed to bind metrics listener",
            ),
        ] {
            let primary_probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let primary = primary_probe.local_addr().unwrap();
            drop(primary_probe);
            let mut config = ServerConfig::local(primary.port());
            config.metrics_enabled = true;
            config.metrics_listen = addr;
            let error = tokio::time::timeout(
                Duration::from_secs(2),
                serve_file_profile(
                    metrics_test_decode(),
                    TranscriptStyle::Raw,
                    FileFamily::V4,
                    config,
                    None,
                    None,
                ),
            )
            .await
            .expect("invalid configuration must fail before serving")
            .unwrap_err();
            assert!(format!("{error:#}").contains(expected), "{error:#}");
            // A failed metrics bind cannot retain the already-bound API socket.
            tokio::net::TcpListener::bind(primary).await.unwrap();
        }
    }

    #[tokio::test]
    async fn test_v4_metrics_listener_released_when_server_aborted() {
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = probe.local_addr().unwrap();
        drop(probe);
        let mut config = ServerConfig::local(0);
        config.metrics_enabled = true;
        config.metrics_listen = address;
        let server = tokio::spawn(serve_file_profile(
            metrics_test_decode(),
            TranscriptStyle::Raw,
            FileFamily::V4,
            config,
            None,
            None,
        ));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(1))
            .build()
            .unwrap();
        let url = format!("http://{address}/metrics");
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if client
                    .get(&url)
                    .send()
                    .await
                    .is_ok_and(|r| r.status() == StatusCode::OK)
                {
                    break;
                }
                assert!(!server.is_finished());
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if tokio::net::TcpListener::bind(address).await.is_ok() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_v4_file_vad_uses_one_file_runner_for_all_consumers() {
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let mut config = ServerConfig::local(addr.port());
        config.limits.max_audio_secs = 75;
        config.limits.jobs_enabled = true;
        let calls = Arc::new(AtomicUsize::new(0));
        let decode: NativeRun = Arc::new({
            let calls = calls.clone();
            move |body, limit, _, abort| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert_eq!(limit, Some(75.0));
                assert!(!abort.load(Ordering::Relaxed));
                if body == Bytes::from_static(b"too long") {
                    return Err(GigasttError::AudioTooLong {
                        observed_secs: 76.0,
                        limit_secs: 75.0,
                    });
                }
                assert_eq!(body, Bytes::from_static(b"fixture"));
                Ok(TranscribeResult {
                    text: "speech".into(),
                    words: vec![],
                    duration_s: 46.0,
                    confidence: None,
                })
            }
        });
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_file_profile(
            decode,
            TranscriptStyle::Raw,
            FileFamily::V4Vad,
            config,
            None,
            Some(shutdown_rx),
        ));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let url = |path: &str| format!("http://{addr}{path}");
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.get(url("/ready")).send().await.is_err() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        for route in ["/health", "/v1/models"] {
            let metadata: serde_json::Value = client
                .get(url(route))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(
                metadata["file_vad"],
                json!({"type":"gigaam", "max_audio_seconds":75.0})
            );
            assert_eq!(metadata["variant"], "gigaam-v4-rnnt-raw-fp32");
            assert_eq!(metadata["streaming"], false);
        }
        for route in ["/v1/transcribe", "/v1/transcribe/stream", "/v1/jobs"] {
            let response = client
                .post(url(&format!("{route}?vad=false")))
                .body("fixture")
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                response.json::<serde_json::Value>().await.unwrap()["code"],
                "unsupported_v4_option"
            );
        }
        let openai = || {
            reqwest::multipart::Form::new()
                .text("model", "gigaam-v4-rnnt-raw-fp32")
                .part(
                    "file",
                    reqwest::multipart::Part::text("fixture").file_name("fixture.wav"),
                )
        };
        let response = client
            .post(url("/v1/audio/transcriptions?vad=false"))
            .multipart(openai())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let response = client
            .post(url("/v1/transcribe"))
            .body("too long")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap()["code"],
            "audio_too_long"
        );
        let result: serde_json::Value = client
            .post(url("/v1/transcribe"))
            .body("fixture")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(result["text"], "speech");
        assert_eq!(result["duration"], 46.0);
        let events = client
            .post(url("/v1/transcribe/stream"))
            .body("fixture")
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let payloads: Vec<_> = events
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(payloads.len(), 1);
        let event: serde_json::Value = serde_json::from_str(payloads[0]).unwrap();
        assert_eq!(event["type"], "final");
        assert_eq!(event["text"], "speech");
        let result: serde_json::Value = client
            .post(url("/v1/audio/transcriptions"))
            .multipart(openai())
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(result["text"], "speech");

        let submitted = client
            .post(url("/v1/jobs"))
            .body("fixture")
            .send()
            .await
            .unwrap();
        assert_eq!(submitted.status(), StatusCode::ACCEPTED);
        let job: serde_json::Value = submitted.json().await.unwrap();
        let result_url = url(&format!(
            "/v1/jobs/{}/result",
            job["job_id"].as_str().unwrap()
        ));
        let result: serde_json::Value = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let response = client.get(&result_url).send().await.unwrap();
                if response.status() == StatusCode::OK {
                    break response.json().await.unwrap();
                }
                assert_eq!(response.status(), StatusCode::CONFLICT);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(result["text"], "speech");
        assert_eq!(result["duration"], 46.0);
        assert_eq!(calls.load(Ordering::Relaxed), 5);
        shutdown_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn test_v4_pool_checkout_timeout_upload_retry_hint() {
        // Saturate the real file-profile upload route without loading a model.
        // The fake decoder holds the input permit until explicitly released.
        for (configured, expected) in [(30, 30), (7, 7), (0, 1)] {
            let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = probe.local_addr().unwrap();
            drop(probe);
            let mut config = ServerConfig::local(addr.port());
            config.limits.pool_checkout_timeout_secs = configured;
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            let _release_on_drop = ReleaseOnDrop(release.clone());
            let calls = Arc::new(AtomicUsize::new(0));
            let decode: NativeRun = Arc::new({
                let entered = entered.clone();
                let release = release.clone();
                let calls = calls.clone();
                move |_, _, _, _| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    entered.notify_one();
                    while !release.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(GigasttError::Cancelled)
                }
            });
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
            let server = tokio::spawn(serve_file_profile(
                decode,
                TranscriptStyle::Raw,
                FileFamily::V4,
                config,
                None,
                Some(shutdown_rx),
            ));
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if client
                        .get(format!("http://{addr}/ready"))
                        .send()
                        .await
                        .is_ok_and(|response| response.status().is_success())
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            let first = tokio::spawn({
                let client = client.clone();
                async move {
                    client
                        .post(format!("http://{addr}/v1/transcribe"))
                        .body("fixture")
                        .send()
                        .await
                        .unwrap()
                }
            });
            tokio::time::timeout(Duration::from_secs(2), entered.notified())
                .await
                .unwrap();
            let busy = client
                .post(format!("http://{addr}/v1/transcribe"))
                .body("fixture")
                .send()
                .await
                .unwrap();
            assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
            let retry_after = busy.headers()["retry-after"].to_str().unwrap().to_owned();
            let payload: serde_json::Value = busy.json().await.unwrap();
            release.store(true, Ordering::Relaxed);
            first.await.unwrap();
            shutdown_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(5), server)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(payload["code"], "upload_busy");
            assert_eq!(retry_after, expected.to_string(), "configured={configured}");
            assert_eq!(payload["retry_after_ms"], expected * 1000);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_v4_pool_checkout_timeout_semaphore_waits() {
        // Exercise the real FileRunner and the native WS checkout timeout
        // expression against the same normalized limits and occupied slot.
        for configured in [0_u64, 7, 30] {
            let mut runner = fake_runner(Arc::new(|_, _, _, _| panic!("unexpected decode")));
            let mut limits = RuntimeLimits {
                pool_checkout_timeout_secs: configured,
                ..Default::default()
            };
            limits.normalize_pool_checkout_timeout();
            runner.limits = Arc::new(limits);
            let held = runner.slot.clone().acquire_owned().await.unwrap();
            let start = tokio::time::Instant::now();
            let (file, native) = tokio::join!(
                async {
                    let outcome = runner
                        .run(
                            Bytes::from_static(b"fixture"),
                            LanguageHint::default(),
                            Arc::new(AtomicBool::new(false)),
                        )
                        .await;
                    assert!(matches!(outcome, Err(RunError::PoolTimeout)));
                    start.elapsed()
                },
                async {
                    let outcome = tokio::time::timeout(
                        Duration::from_secs(runner.limits.pool_checkout_timeout_secs),
                        runner.slot.clone().acquire_owned(),
                    )
                    .await;
                    assert!(outcome.is_err());
                    start.elapsed()
                },
            );
            let expected = configured.max(1);
            assert_eq!(file, Duration::from_secs(expected));
            assert_eq!(native, Duration::from_secs(expected));
            assert_eq!(config::pool_retry_after_secs(&runner.limits), expected);
            assert_eq!(
                config::pool_retry_after_ms(&runner.limits),
                (expected * 1000) as u32
            );
            let response = api_run_error(RunError::PoolTimeout, &runner).into_response();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(response.headers()["retry-after"], expected.to_string());
            let payload: serde_json::Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(payload["retry_after_ms"], expected * 1000);
            assert_eq!(runner.slot.available_permits(), 0);
            drop(held);
            assert_eq!(runner.slot.available_permits(), 1);
        }
    }

    #[test]
    fn test_v4_timeout_marker_matches_job_error_contract() {
        assert_eq!(RunError::Timeout.to_string(), "inference_timeout");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_v4_cancel_running_keeps_permit_until_native_completion() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let released = Arc::new(AtomicBool::new(false));
        let _release_on_drop = ReleaseOnDrop(released.clone());
        let observed = Arc::new(AtomicBool::new(false));
        let runner = fake_runner(Arc::new({
            let entered = entered.clone();
            let released = released.clone();
            let observed = observed.clone();
            move |_, _, _, abort| {
                entered.notify_one();
                while !released.load(Ordering::Relaxed) {
                    if abort.load(Ordering::Relaxed) {
                        observed.store(true, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(GigasttError::Cancelled)
            }
        }));
        let abort = Arc::new(AtomicBool::new(false));
        let task = tokio::spawn({
            let runner = runner.clone();
            let abort = abort.clone();
            async move {
                runner
                    .run(
                        Bytes::from_static(b"fixture"),
                        LanguageHint::default(),
                        abort,
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(2), entered.notified())
            .await
            .unwrap();
        abort.store(true, Ordering::Relaxed);
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), task)
                .await
                .unwrap()
                .unwrap(),
            Err(RunError::Core(GigasttError::Cancelled))
        ));
        assert_eq!(runner.slot.available_permits(), 0);
        // Let the native fake acknowledge the abort before actually returning.
        tokio::time::timeout(Duration::from_secs(2), async {
            while !observed.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        released.store(true, Ordering::Relaxed);
        runner.tracker.close();
        tokio::time::timeout(Duration::from_secs(2), runner.tracker.wait())
            .await
            .unwrap();
        assert_eq!(runner.slot.available_permits(), 1);
    }

    #[tokio::test]
    async fn test_v4_cancelled_waiter_never_decodes() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runner = fake_runner(Arc::new({
            let calls = calls.clone();
            move |_, _, _, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                Err(GigasttError::Cancelled)
            }
        }));
        let _occupied = runner.slot.clone().acquire_owned().await.unwrap();
        let flag = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            runner
                .run(
                    Bytes::from_static(b"fixture"),
                    LanguageHint::default(),
                    flag
                )
                .await,
            Err(RunError::Core(GigasttError::Cancelled))
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_v4_timeout_and_disconnect_abort_without_releasing_native_slot() {
        for disconnect in [false, true] {
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            let _release_on_drop = ReleaseOnDrop(release.clone());
            let observed = Arc::new(AtomicBool::new(false));
            let mut runner = fake_runner(Arc::new({
                let entered = entered.clone();
                let release = release.clone();
                let observed = observed.clone();
                move |_, limit, _, abort| {
                    assert_eq!(limit, Some(3.0));
                    entered.notify_one();
                    while !release.load(Ordering::Relaxed) {
                        if abort.load(Ordering::Relaxed) {
                            observed.store(true, Ordering::Relaxed);
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(GigasttError::Cancelled)
                }
            }));
            let limits = RuntimeLimits {
                max_audio_secs: 3,
                inference_timeout_secs: 1,
                ..Default::default()
            };
            runner.limits = Arc::new(limits);
            let task = tokio::spawn({
                let runner = runner.clone();
                async move {
                    runner
                        .run(
                            Bytes::from_static(b"fixture"),
                            LanguageHint::default(),
                            Arc::new(AtomicBool::new(false)),
                        )
                        .await
                }
            });
            tokio::time::timeout(Duration::from_secs(2), entered.notified())
                .await
                .unwrap();
            if disconnect {
                task.abort();
                assert!(task.await.unwrap_err().is_cancelled());
            } else {
                assert!(matches!(
                    tokio::time::timeout(Duration::from_secs(3), task)
                        .await
                        .unwrap()
                        .unwrap(),
                    Err(RunError::Timeout)
                ));
            }
            assert_eq!(runner.slot.available_permits(), 0);
            tokio::time::timeout(Duration::from_secs(2), async {
                while !observed.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap();
            release.store(true, Ordering::Relaxed);
            runner.tracker.close();
            tokio::time::timeout(Duration::from_secs(2), runner.tracker.wait())
                .await
                .unwrap();
            assert_eq!(runner.slot.available_permits(), 1);
        }
    }
}
