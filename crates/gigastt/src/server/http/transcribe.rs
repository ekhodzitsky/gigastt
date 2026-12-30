//! Synchronous file transcription (`POST /v1/transcribe`).

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::Serialize;
use std::sync::{Arc, OnceLock};

use super::super::config::RuntimeLimits;
use super::super::file_transcribe::{
    AdmittedFile, FileCompletion, FileOptionError, FileTranscribeOpts,
};
use super::super::metrics::MetricsRegistry;
use super::super::transcription_control::WatchdogOutcome;
use gigastt_core::error::GigasttError;
use gigastt_core::export::Segment;
use gigastt_core::inference::{
    DiarizationOutcome, Engine, OwnedReservation, SessionTriplet, TranscribeResult,
    TranscriptSnapshot,
};

use super::error::{
    ApiError, api_error, api_inference_timeout_error, api_pool_closed_error, api_timeout_error,
};
use super::export::{ExportParams, render_export_response};
use super::state::AppState;

/// Transcription response.
#[derive(Serialize)]
pub struct TranscribeResponse {
    /// Full recognized transcript text.
    pub text: String,
    /// Word-level timing, confidence, and optional speaker annotations.
    pub words: Vec<gigastt_core::inference::WordInfo>,
    /// Duration of the submitted audio in seconds.
    pub duration: f64,
    /// Mean confidence across all words (duration-weighted average of
    /// `words[].confidence`): an average of per-word softmax scores, not a
    /// calibrated transcript probability. Additive; omitted when no words
    /// were decoded so the pre-field response shape is preserved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Word timestamps grouped into segments, only when `?segments=true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<Segment>>,
    /// Present only when `?diarization=true` could not label speakers.
    /// The transcript is still complete.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diarization: Option<DiarizationNotice>,
}

/// Capability notice attached to a transcription response when a
/// `?diarization=true` request produced no speaker labels. Makes the reason
/// visible to the client instead of returning an all-empty-speaker transcript
/// with HTTP 200 and no explanation.
#[derive(Serialize)]
pub struct DiarizationNotice {
    /// Always `"unavailable"` — the notice only appears when diarization was
    /// requested and did not label speakers.
    pub status: &'static str,
    /// Machine-readable cause: `"duration_ceiling"`, `"no_speaker_model"`, or
    /// `"pipeline_error"`.
    pub reason: &'static str,
    /// Human-readable, non-sensitive explanation.
    pub message: String,
    /// Length of the submitted audio in seconds — present only for the duration
    /// ceiling, so the client can see what was too long.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_seconds: Option<f64>,
    /// The clusterer's single-pass ceiling in seconds — present only for the
    /// duration ceiling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ceiling_seconds: Option<f64>,
}

/// Map a [`DiarizationOutcome`] to the client-facing [`DiarizationNotice`].
///
/// `Applied` (and any future success) yields `None` — no notice, so a
/// successful or unrequested diarization leaves the response shape untouched.
/// Every declined case carries a distinct `reason`, and the duration ceiling
/// also carries the input and ceiling seconds.
fn diarization_notice(outcome: DiarizationOutcome) -> Option<DiarizationNotice> {
    match outcome {
        DiarizationOutcome::Applied => None,
        DiarizationOutcome::NoSpeakerModel => Some(DiarizationNotice {
            status: "unavailable",
            reason: "no_speaker_model",
            message: "diarization was requested but no speaker model is loaded".to_string(),
            input_seconds: None,
            ceiling_seconds: None,
        }),
        DiarizationOutcome::DurationCeiling {
            input_secs,
            ceiling_secs,
        } => Some(DiarizationNotice {
            status: "unavailable",
            reason: "duration_ceiling",
            message: format!(
                "diarization skipped: input {input_secs:.0}s exceeds the {ceiling_secs:.0}s \
                 single-pass limit; the transcript is complete but has no speaker labels"
            ),
            input_seconds: Some(input_secs),
            ceiling_seconds: Some(ceiling_secs),
        }),
        DiarizationOutcome::Failed => Some(DiarizationNotice {
            status: "unavailable",
            reason: "pipeline_error",
            message: "diarization failed; the transcript is complete but has no speaker labels"
                .to_string(),
            input_seconds: None,
            ceiling_seconds: None,
        }),
        // `DiarizationOutcome` is `#[non_exhaustive]`; a future variant should
        // add its own notice above. Until then, prefer silence over a wrong one.
        _ => None,
    }
}

pub(super) fn resolve_file_input(
    params: &ExportParams,
) -> Result<Option<(gigastt_core::inference::audio::TelephonyCodec, u32)>, ApiError> {
    params
        .raw_codec()
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, &e.message, e.code))
}

/// Both file and streaming requests reserve before decoding so the pool bounds
/// concurrent work. The blocking worker can outlive the requesting connection.
pub(super) async fn reserve_batch_slot(
    engine: &Engine,
    limits: &RuntimeLimits,
    metrics: Option<&Arc<MetricsRegistry>>,
) -> Result<OwnedReservation<SessionTriplet>, ApiError> {
    let checkout_start = std::time::Instant::now();
    let wait = std::time::Duration::from_secs(limits.pool_checkout_timeout_secs);
    let checkout = super::super::checkout::reserve(engine.pool_for_batch());
    let reservation = match tokio::time::timeout(wait, checkout).await {
        Ok(Ok(guard)) => Some(guard),
        Ok(Err(_)) => return Err(api_pool_closed_error()),
        Err(_) => None,
    };
    if let Some(reg) = metrics {
        if reservation.is_none() {
            reg.counter_inc("gigastt_pool_timeouts_total", &[], 1);
        }
        reg.histogram_record(
            "gigastt_pool_checkout_duration_seconds",
            &[],
            checkout_start.elapsed().as_secs_f64(),
        );
    }
    reservation.ok_or_else(|| api_timeout_error(limits))
}

/// Enforce the current upload limit even when a handler bypasses DefaultBodyLimit.
pub(super) fn validate_audio_body(body: &[u8], limits: &RuntimeLimits) -> Result<(), ApiError> {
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
    Ok(())
}

/// REST and OpenAI share admission and execution but render different responses.
pub(super) async fn run_file_transcription(
    state: &AppState,
    body: Bytes,
    params: &ExportParams,
    diar_sink: Option<Arc<OnceLock<DiarizationOutcome>>>,
) -> Result<TranscribeResult, ApiError> {
    let limits = state.limits.load();
    validate_audio_body(&body, &limits)?;
    let raw_codec = resolve_file_input(params)?;
    // Validation and checkout must use the same engine even during reload.
    let engine = state.engine.load_full();
    let mut opts =
        FileTranscribeOpts::validated(params, &engine, raw_codec, limits.max_audio_secs_opt())
            .map_err(file_option_error)?;
    super::export::export_format(params)?;
    opts.diarization_outcome = diar_sink;

    let metrics = state.metrics_registry.as_ref();
    let reservation = reserve_batch_slot(&engine, &limits, metrics).await?;
    let file = AdmittedFile {
        engine,
        reservation,
        body,
        opts,
    };
    let timeout = limits.inference_timeout_secs;
    let completion = file.run(&state.tracker, &state.shutdown, timeout).await;
    file_result(completion, metrics, timeout)
}

pub(super) fn file_option_error(error: FileOptionError) -> ApiError {
    match error {
        FileOptionError::Variant => api_error(
            StatusCode::CONFLICT,
            "Requested model variant is not loaded",
            "variant_not_loaded",
        ),
        FileOptionError::Override(e) => api_error(StatusCode::CONFLICT, e.message(), e.code()),
        FileOptionError::Hotwords(e) => api_error(StatusCode::BAD_REQUEST, e.message(), e.code()),
    }
}

fn file_result(
    completion: FileCompletion,
    metrics: Option<&Arc<MetricsRegistry>>,
    inference_timeout_secs: u64,
) -> Result<TranscribeResult, ApiError> {
    let result = match completion.outcome {
        WatchdogOutcome::Joined(r) => r,
        WatchdogOutcome::TimedOut => {
            if let Some(reg) = metrics {
                reg.counter_inc("gigastt_inference_timeouts_total", &[], 1);
            }
            tracing::error!(
                "REST inference made no progress for {inference_timeout_secs}s — aborting"
            );
            return Err(api_inference_timeout_error(completion.partial.get()));
        }
    };
    if let Some(reg) = metrics {
        reg.histogram_record(
            "gigastt_inference_duration_seconds",
            &[],
            completion.start.elapsed().as_secs_f64(),
        );
    }
    let transcript = result.map_err(|error| {
        tracing::error!("spawn_blocking join error: {error}");
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Internal server error",
            "internal",
        )
    })?;
    transcript.map_err(|error| file_inference_error(error, &completion.partial))
}

fn file_inference_error(error: GigasttError, partial: &TranscriptSnapshot) -> ApiError {
    match error {
        // A disconnected client has already dropped the handler. A connected
        // client can still recover its partial transcript during shutdown.
        GigasttError::Cancelled => super::error::api_error_with_partial(
            StatusCode::SERVICE_UNAVAILABLE,
            "Server is shutting down",
            "cancelled",
            partial.get(),
        ),
        GigasttError::AudioTooLong { .. } => api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            &error.to_string(),
            error.code(),
        ),
        _ => {
            tracing::error!("Transcription error: {error}");
            api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Transcription failed. Check audio format.",
                "transcription_error",
            )
        }
    }
}

/// POST /v1/transcribe — upload audio file, get full transcript.
///
/// Accepts raw audio body. Supported formats: WAV (including G.711 A-law /
/// μ-law and G.722 inside WAV), MP3, M4A/AAC, OGG, FLAC — plus headerless
/// telephony streams when `?codec=pcmu|pcma|g722&sample_rate=N` is given.
/// Max body size enforced by the axum `DefaultBodyLimit` layer configured
/// from [`RuntimeLimits::body_limit_bytes`] (default 50 MiB).
pub async fn transcribe(
    State(state): State<Arc<AppState>>,
    Query(params): Query<ExportParams>,
    body: Bytes,
) -> Result<Response, ApiError> {
    // Only sink the diarization outcome when diarization was requested, so a
    // `?diarization=true` request that produces no speaker labels can be turned
    // into a visible notice instead of an all-empty-speaker transcript.
    let diar_sink: Option<Arc<OnceLock<DiarizationOutcome>>> =
        (params.diarization == Some(true)).then(|| Arc::new(OnceLock::new()));
    let result = run_file_transcription(&state, body, &params, diar_sink.clone()).await?;
    let outcome = diar_sink.as_ref().and_then(|sink| sink.get().copied());
    render_transcript(result, &params, outcome)
}

pub(super) fn render_transcript(
    result: TranscribeResult,
    params: &ExportParams,
    outcome: Option<DiarizationOutcome>,
) -> Result<Response, ApiError> {
    if let Some(rendered) = render_export_response(&result, params)? {
        Ok(rendered)
    } else {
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
            diarization: outcome.and_then(diarization_notice),
        })
        .into_response())
    }
}

#[cfg(test)]
mod diarization_notice_tests {
    use super::*;

    #[test]
    fn test_applied_yields_no_notice() {
        // A successful diarization needs no notice: speakers ride on the words.
        assert!(diarization_notice(DiarizationOutcome::Applied).is_none());
    }

    #[test]
    fn test_duration_ceiling_carries_numbers_and_reason() {
        let notice = diarization_notice(DiarizationOutcome::DurationCeiling {
            input_secs: 5400.0,
            ceiling_secs: 3600.0,
        })
        .expect("a declined ceiling must produce a notice");
        assert_eq!(notice.status, "unavailable");
        assert_eq!(notice.reason, "duration_ceiling");
        assert_eq!(notice.input_seconds, Some(5400.0));
        assert_eq!(notice.ceiling_seconds, Some(3600.0));

        // The wire JSON carries both numbers and the machine-readable reason.
        let json = serde_json::to_value(&notice).expect("serialize");
        assert_eq!(json["reason"], "duration_ceiling");
        assert_eq!(json["input_seconds"], 5400.0);
        assert_eq!(json["ceiling_seconds"], 3600.0);
    }

    #[test]
    fn test_no_speaker_model_reason_without_numbers() {
        let notice = diarization_notice(DiarizationOutcome::NoSpeakerModel).expect("notice");
        assert_eq!(notice.reason, "no_speaker_model");
        assert!(notice.input_seconds.is_none());
        assert!(notice.ceiling_seconds.is_none());
        // `skip_serializing_if` keeps the number fields out of the JSON entirely.
        let json = serde_json::to_value(&notice).expect("serialize");
        assert!(json.get("input_seconds").is_none());
        assert!(json.get("ceiling_seconds").is_none());
    }

    #[test]
    fn test_failed_maps_to_pipeline_error() {
        let notice = diarization_notice(DiarizationOutcome::Failed).expect("notice");
        assert_eq!(notice.reason, "pipeline_error");
        assert!(notice.input_seconds.is_none());
    }

    #[test]
    fn test_response_omits_diarization_field_when_absent() {
        // The default (not-requested / succeeded) response must be byte-shape
        // compatible: no `diarization` key at all.
        let resp = TranscribeResponse {
            text: "hi".to_string(),
            words: Vec::new(),
            duration: 1.0,
            confidence: None,
            segments: None,
            diarization: None,
        };
        let json = serde_json::to_value(&resp).expect("serialize");
        assert!(
            json.get("diarization").is_none(),
            "diarization must be omitted when there is no notice"
        );
    }
}
