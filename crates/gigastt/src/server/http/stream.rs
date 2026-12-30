//! Server-Sent Events streaming transcription (`POST /v1/transcribe/stream`).

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::StreamExt;
use futures_util::stream::Stream;
use gigastt_core::error::GigasttError;
use gigastt_core::inference::audio::AudioChunks;
use gigastt_core::inference::{CommitPolicy, Engine, OwnedReservation, SessionTriplet};
use std::sync::Arc;

use super::error::{ApiError, api_error};
use super::state::AppState;
use super::stream_watchdog::{StreamWatchdog, spawn_stream};
use super::transcribe::reserve_batch_slot;

/// Keep both file streams on the same one-second cadence at 16 kHz.
pub(super) const STREAM_CHUNK_SAMPLES: usize = 16_000;

/// Maximum time a file-stream producer waits for a reader to drain its queue.
pub(super) const STREAM_SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Keep FIFO delivery bounded without pinning an inference reservation behind
/// an unread response. On cancellation a final/error can still be queued if
/// capacity is immediately available; a full queue is never waited on again.
/// The token must belong to this request, not the server shutdown token.
pub(super) async fn send_stream_item<T>(
    tx: &tokio::sync::mpsc::Sender<T>,
    item: T,
    cancel: &tokio_util::sync::CancellationToken,
    abort: &std::sync::atomic::AtomicBool,
) -> bool {
    use tokio::sync::mpsc::error::TrySendError;
    let delivered = match tx.try_send(item) {
        Ok(()) => return true,
        Err(TrySendError::Closed(_)) => false,
        Err(TrySendError::Full(item)) => {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => false,
                result = tokio::time::timeout(STREAM_SEND_TIMEOUT, tx.send(item)) => {
                    match result {
                        Ok(result) => result.is_ok(),
                        Err(_) => {
                            tracing::warn!("SSE reader stalled; cancelling transcription");
                            false
                        }
                    }
                }
            }
        }
    };
    if !delivered {
        abort.store(true, std::sync::atomic::Ordering::Relaxed);
        cancel.cancel();
    }
    delivered
}

/// Native SSE mixes channels and does not provide speaker labels.
#[derive(Default, serde::Deserialize)]
pub struct StreamQuery {
    commit_policy: Option<String>,
    channels: Option<String>,
}

/// Probe the container (optional duration ceiling) and open a lazy
/// [`AudioChunks`] iterator. Shared by native SSE and OpenAI stream so both
/// reserve a pool slot before expanding audio and never materialize full PCM.
pub(super) fn open_stream_chunks_blocking(
    body: Bytes,
    max_audio_secs: Option<f64>,
) -> Result<AudioChunks, anyhow::Error> {
    // Reject declared durations with 413. The decoder enforces the same limit
    // incrementally for containers with no declared duration.
    if let Some(limit) = max_audio_secs
        && let Ok(Some(declared)) =
            gigastt_core::inference::audio::probe_duration_bytes(body.clone())
        && declared > limit
    {
        return Err(anyhow::Error::from(GigasttError::AudioTooLong {
            observed_secs: declared,
            limit_secs: limit,
        }));
    }
    AudioChunks::from_bytes(body, STREAM_CHUNK_SAMPLES, max_audio_secs)
}

/// Validate before taking capacity and reserve before decoding compressed audio.
/// Keep the same engine and its pool across a concurrent reload.
pub(super) async fn reserve_stream(
    state: &AppState,
    body: &[u8],
    limits: &super::super::config::RuntimeLimits,
) -> Result<(Arc<Engine>, OwnedReservation<SessionTriplet>), ApiError> {
    super::transcribe::validate_audio_body(body, limits)?;
    let engine = state.engine.load_full();
    let reservation = reserve_batch_slot(&engine, limits, state.metrics_registry.as_ref()).await?;
    Ok((engine, reservation))
}

/// Keep admission and upload ownership inside the tracked worker, including
/// after a cancelled handler or probe timeout has returned its HTTP response.
pub(super) async fn open_stream_chunks(
    state: &AppState,
    body: Bytes,
    reservation: OwnedReservation<SessionTriplet>,
    limits: &super::super::config::RuntimeLimits,
) -> Result<(AudioChunks, Bytes, OwnedReservation<SessionTriplet>), ApiError> {
    use super::super::transcription_control::{
        AbortOnDrop, WatchdogOutcome, await_transcription_watchdog,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let max_audio_secs = limits.max_audio_secs_opt();
    let abort = Arc::new(AtomicBool::new(state.shutdown.is_cancelled()));
    let _cancel_on_drop = AbortOnDrop(abort.clone());
    let worker_abort = abort.clone();
    let handle = state.tracker.spawn_blocking(move || {
        let upload_lifetime = body.clone();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let check_active = || {
                anyhow::ensure!(
                    !worker_abort.load(Ordering::Relaxed),
                    GigasttError::Cancelled
                );
                Ok(())
            };
            check_active()?;
            let chunks = open_stream_chunks_blocking(body, max_audio_secs)?;
            check_active()?;
            Ok((chunks, upload_lifetime, reservation))
        }))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("Audio decode thread panicked")))
    });
    match await_transcription_watchdog(
        handle,
        &AtomicU64::new(0),
        &abort,
        limits.inference_timeout_secs,
        &state.shutdown,
    )
    .await
    {
        WatchdogOutcome::TimedOut => {
            if let Some(metrics) = &state.metrics_registry {
                metrics.counter_inc("gigastt_inference_timeouts_total", &[], 1);
            }
            Err(super::error::api_inference_timeout_error(None))
        }
        WatchdogOutcome::Joined(result) => result
            .map_err(|error| {
                tracing::error!("SSE probe join error: {error}");
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal server error",
                    "internal",
                )
            })?
            .map_err(map_stream_open_error),
    }
}

/// After headers, both adapters report decode failures in the event stream.
fn late_decode_error(error: anyhow::Error) -> (&'static str, &'static str) {
    tracing::error!("SSE audio decode error: {error:#}");
    let typed = error.downcast_ref::<GigasttError>();
    let message = match typed {
        Some(GigasttError::AudioTooLong { .. }) => "Audio exceeds the configured duration limit.",
        _ => "Failed to decode audio file. Check format.",
    };
    (typed.map_or("invalid_audio", |e| e.code()), message)
}

/// Only completed inference resets the deadline, even if it produced no segments.
pub(super) fn decode_next<T>(
    chunks: &mut AudioChunks,
    watchdog: &StreamWatchdog,
    inference_message: &'static str,
    process: impl FnOnce(&[f32]) -> Result<T, GigasttError>,
) -> Result<Option<T>, (&'static str, &'static str)> {
    let Some(chunk) = chunks.next_chunk().map_err(late_decode_error)? else {
        return Ok(None);
    };
    let segments = process(chunk).map_err(|e| {
        tracing::error!("SSE transcription error: {e}");
        (e.code(), inference_message)
    })?;
    watchdog.progress();
    Ok(Some(segments))
}

/// Stable machine-readable code and sanitized message shared by SSE adapters.
pub(super) struct StreamError {
    pub(super) code: &'static str,
    pub(super) message: String,
}

/// Render a transcript segment or terminal error for the SSE data field.
pub(super) fn sse_data_payload(
    result: &Result<gigastt_core::inference::TranscriptSegment, StreamError>,
) -> String {
    match result {
        Ok(seg) => {
            let ty = if seg.is_final { "final" } else { "partial" };
            let mut payload = serde_json::json!({
                "type": ty,
                "text": seg.text,
                "committed": seg.committed,
                "tentative": seg.tentative,
                "timestamp": seg.timestamp,
                "words": seg.words,
            });
            // Same omission contract as the WS segment payload: no words →
            // no `confidence` key at all.
            if let Some(confidence) = seg.confidence {
                payload["confidence"] = confidence.into();
            }
            // Same omission as the WebSocket segment: absent means not cut.
            if seg.truncated {
                payload["truncated"] = true.into();
            }
            payload.to_string()
        }
        Err(err) => serde_json::json!({
            "type": "error",
            "message": err.message,
            "code": err.code,
        })
        .to_string(),
    }
}

/// POST /v1/transcribe/stream — upload audio file, get SSE stream of partial/final results.
///
/// Real streaming: audio is processed chunk-by-chunk inside `spawn_blocking`,
/// and segments are sent to the SSE stream via an mpsc channel as they are produced.
pub async fn transcribe_stream(
    State(state): State<Arc<AppState>>,
    Query(query): Query<StreamQuery>,
    body: Bytes,
) -> Result<Sse<impl Stream<Item = Result<Event, std::convert::Infallible>>>, ApiError> {
    let bad_request = StatusCode::BAD_REQUEST;
    let policy = query.commit_policy.as_deref().unwrap_or("auto");
    let Some(commit_policy) = CommitPolicy::parse_token(policy) else {
        let msg = "Unsupported commit_policy. Supported: auto, on_finalize, stable_prefix";
        return Err(api_error(bad_request, msg, "invalid_commit_policy"));
    };
    if query.channels.as_deref().is_some_and(|v| v != "mono") {
        let msg =
            "SSE supports mono only. Use /v1/transcribe?channels=split for separate speakers.";
        return Err(api_error(bad_request, msg, "invalid_channels"));
    }
    let limits = state.limits.load();
    let (engine, reservation) = reserve_stream(&state, &body, &limits).await?;
    let (chunks, upload_lifetime, mut reservation) =
        open_stream_chunks(&state, body, reservation, &limits).await?;

    let (tx, rx) = tokio::sync::mpsc::channel(16);
    let seconds = limits.inference_timeout_secs;
    let partial = Arc::new(gigastt_core::inference::TranscriptSnapshot::default());
    let response_partial = partial.clone();
    let response_watchdog = spawn_stream(&state, seconds, tx, move |watchdog, tx| {
        let _upload_lifetime = upload_lifetime;
        let runtime = tokio::runtime::Handle::current();
        let send = |item| runtime.block_on(watchdog.send(tx, item));
        let report_error = |code, message: &str| {
            if !watchdog.claim_finish() {
                return;
            }
            if let Some(segment) = partial.get()
                && !send(Ok(segment))
            {
                return;
            }
            let _ = send(Err(StreamError {
                code,
                message: message.into(),
            }));
        };
        // catch_unwind ensures the triplet is returned to the pool even on panic.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut stream_state = engine.create_state(false);
            stream_state.commit_policy = commit_policy;
            stream_state.abort = Some(watchdog.abort_flag());
            stream_state.partial = Some(partial.clone());
            let mut chunks = chunks;

            loop {
                if watchdog.is_cancelled() {
                    tracing::info!("SSE transcription cancelled by shutdown");
                    if !watchdog.claim_finish() {
                        return;
                    }
                    let segment = engine.flush_truncated(&mut stream_state);
                    let _ = send(Ok(segment));
                    return;
                }
                match decode_next(
                    &mut chunks,
                    watchdog,
                    "Transcription failed. Please check audio format.",
                    |chunk| engine.process_chunk(chunk, &mut stream_state, &mut reservation),
                ) {
                    Ok(None) => break,
                    Err((code, message)) => {
                        report_error(code, message);
                        return;
                    }
                    Ok(Some(segs)) => {
                        for seg in segs {
                            if !send(Ok(seg)) {
                                // Reader disconnected, stalled, or shutdown interrupted the send.
                                return;
                            }
                        }
                    }
                }
            }

            // Final decode of the sub-stride remainder, then flush. Terminal
            // delivery follows the same bounded wait as ordinary segments.
            match engine.try_finish_stream(&mut stream_state, &mut reservation) {
                Ok(Some(segment)) => {
                    if !watchdog.claim_finish() {
                        return;
                    }
                    let _ = send(Ok(segment));
                }
                Ok(None) => {
                    let _ = watchdog.claim_finish();
                }
                Err(error) => {
                    tracing::error!("Final SSE decode failed: {error:#}");
                    report_error(error.code(), "Failed to finish transcription.");
                }
            }
        }));

        if result.is_err() {
            tracing::error!("Panic in SSE inference task — triplet recovered");
            report_error("inference_panic", "Inference failed unexpectedly.");
        }
    });

    let stream = response_watchdog
        .response(rx, move || {
            let mut items = Vec::new();
            if let Some(mut segment) = response_partial.get() {
                segment.is_final = false;
                items.push(Ok(segment));
            }
            items.push(Err(StreamError {
                code: "inference_timeout",
                message: "Transcription made no progress within the configured timeout.".into(),
            }));
            items
        })
        .map(|result| Ok(Event::default().data(sse_data_payload(&result))));

    Ok(Sse::new(stream).keep_alive(keep_alive()))
}

/// Keep proxies from dropping either SSE response during long transcriptions.
pub(super) fn keep_alive() -> KeepAlive {
    KeepAlive::new()
        .interval(std::time::Duration::from_secs(15))
        .text("")
}

/// Map probe/open failures for file-stream endpoints to HTTP errors.
pub(super) fn map_stream_open_error(e: anyhow::Error) -> ApiError {
    match e.downcast_ref::<GigasttError>() {
        Some(GigasttError::Cancelled) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Server is shutting down",
            "cancelled",
        ),
        Some(error @ GigasttError::AudioTooLong { .. }) => api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            &error.to_string(),
            error.code(),
        ),
        _ => {
            tracing::error!("Audio decode error: {e:#}");
            api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Failed to decode audio file. Check format.",
                "invalid_audio",
            )
        }
    }
}
