//! WebSocket session ownership, worker cancellation and final delivery.
use super::{ClientMessage, close_frame};
use crate::server::json_text;
use anyhow::Result;
use axum::extract::ws::{Message as WsMessage, WebSocket};
use futures_util::SinkExt;
use gigastt_core::inference::{Engine, SessionTriplet, StreamingState, TranscriptSegment};
use gigastt_core::protocol::ServerMessage;
use std::net::SocketAddr;
use std::sync::{Arc, atomic::Ordering};

mod audio;
mod configure;
mod recovery;
use audio::AudioInput;
pub(super) use configure::malformed_configure;
use recovery::send_abort;

// Keep existing tracing filters stable across the frame submodules.
const LOG_TARGET: &str = module_path!();

pub(super) enum FrameOutcome {
    Continue,
    Break,
}

pub(super) type WsSink = futures_util::stream::SplitSink<WebSocket, WsMessage>;

pub(super) struct StreamControl<'a, P = &'a Arc<gigastt_core::inference::TranscriptSnapshot>> {
    pub abort: &'a Arc<std::sync::atomic::AtomicBool>,
    pub partial: P,
    pub shutdown: &'a tokio_util::sync::CancellationToken,
    pub disconnected: &'a tokio_util::sync::CancellationToken,
    pub timeout_secs: u64,
    pub deadline: tokio::time::Instant,
}

#[derive(Debug, PartialEq)]
pub(super) enum StreamAbort {
    Cancelled,
    Shutdown,
    Timeout,
    SessionLimit,
}

/// Keep the request span on the blocking worker, even after the client leaves.
fn spawn_worker<T: Send + 'static>(
    run: impl FnOnce() -> T + Send + 'static,
) -> tokio::task::JoinHandle<T> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(run))
}

pub(super) async fn await_decode<T, P>(
    mut handle: tokio::task::JoinHandle<T>,
    control: &StreamControl<'_, P>,
) -> Result<Result<T, tokio::task::JoinError>, StreamAbort> {
    let timeout = std::time::Duration::from_secs(control.timeout_secs);
    let reason = tokio::select! {
        biased;
        _ = control.shutdown.cancelled() => StreamAbort::Shutdown,
        _ = control.disconnected.cancelled() => StreamAbort::Cancelled,
        _ = tokio::time::sleep_until(control.deadline) => StreamAbort::SessionLimit,
        joined = &mut handle => return Ok(joined),
        _ = tokio::time::sleep(timeout), if !timeout.is_zero() => StreamAbort::Timeout,
    };
    // Detached decoders keep their slot until the worker exits.
    control.abort.store(true, Ordering::Relaxed);
    Err(reason)
}

pub(super) fn frame_error(code: &str, message: impl Into<String>) -> ServerMessage {
    ServerMessage::Error {
        code: code.into(),
        message: message.into(),
        retry_after_ms: None,
    }
}

/// Serialize once and propagate write failures to the session loop.
pub(super) async fn send_server_message(sink: &mut WsSink, msg: &ServerMessage) -> Result<()> {
    sink.send(WsMessage::Text(json_text(msg).into())).await?;
    Ok(())
}

/// Only the admitted engine can decode this slot, including after a reload.
pub(super) struct Session<'a> {
    engine: Arc<Engine>,
    control: StreamControl<'a>,
    decoder: Option<Decoder>,
    input: AudioInput,
    peer: SocketAddr,
}

impl<'a> Session<'a> {
    pub(super) fn new(
        admitted: super::AdmittedSession,
        control: StreamControl<'a>,
        peer: SocketAddr,
    ) -> Self {
        let slot = admitted.reservation;
        let mut state = admitted.engine.create_state(false);
        state.abort = Some(control.abort.clone());
        state.partial = Some(control.partial.clone());
        Self {
            engine: admitted.engine,
            control,
            decoder: Some(Decoder { state, slot }),
            input: AudioInput::default(),
            peer,
        }
    }
}

struct Decoder {
    state: StreamingState,
    slot: gigastt_core::inference::OwnedReservation<SessionTriplet>,
}

enum StopFailure {
    Abort(StreamAbort),
    Decode(gigastt_core::error::GigasttError),
    Panic,
    Join(tokio::task::JoinError),
}

type StopResult = Result<TranscriptSegment, StopFailure>;

impl Decoder {
    fn catch<T>(&mut self, decode: impl FnOnce(&mut Self) -> T) -> std::thread::Result<T> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(self)))
    }

    // The worker owns the reservation until it exits, even after cancellation.
    async fn finish(mut self, engine: Arc<Engine>, control: &StreamControl<'_>) -> StopResult {
        let handle = spawn_worker(move || {
            self.catch(|d| engine.try_finish_stream(&mut d.state, &mut d.slot))
        });
        let tail = await_decode(handle, control)
            .await
            .map_err(StopFailure::Abort)?
            .map_err(StopFailure::Join)?
            .map_err(|_| StopFailure::Panic)?
            .map_err(StopFailure::Decode)?;
        if control.abort.load(Ordering::Relaxed) {
            return Err(StopFailure::Abort(StreamAbort::Cancelled));
        }
        Ok(tail.unwrap_or_else(TranscriptSegment::empty_final))
    }
}

impl Session<'_> {
    /// Stop sends a single Final before attempting the normal Close handshake.
    pub(super) async fn stop(&mut self, sink: &mut WsSink) -> Result<FrameOutcome> {
        let peer = self.peer;
        tracing::info!("Stop received from {peer}, finalizing");
        let Some(work) = self.decoder.take() else {
            return Ok(FrameOutcome::Break);
        };
        let segment = match work.finish(self.engine.clone(), &self.control).await {
            Ok(segment) => segment,
            Err(failure) => return self.send_finish_error(sink, failure).await,
        };
        send_server_message(sink, &ServerMessage::Final(segment)).await?;
        // A slow peer must not delay teardown indefinitely.
        let close = sink.send(close_frame(1000, "finished"));
        match tokio::time::timeout(std::time::Duration::from_secs(5), close).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::debug!(%peer, %error, "Stop close frame not delivered"),
            Err(_) => tracing::debug!(%peer, "Stop close frame timed out"),
        }
        Ok(FrameOutcome::Break)
    }

    /// A failed stop preserves readable text but never masquerades as a successful final.
    async fn send_finish_error(
        &mut self,
        sink: &mut WsSink,
        failure: StopFailure,
    ) -> Result<FrameOutcome> {
        let peer = self.peer;
        let code = match failure {
            StopFailure::Abort(reason) => return send_abort(sink, &self.control, reason).await,
            StopFailure::Decode(error) => {
                tracing::error!("Final WS decode failed for {peer}: {error:#}");
                error.code()
            }
            StopFailure::Panic => {
                tracing::error!("Panic in WS final decode for {peer} — triplet recovered");
                "inference_panic"
            }
            StopFailure::Join(error) => {
                tracing::error!("Blocking task join error on WS stop for {peer}: {error}");
                "inference_panic"
            }
        };
        let partial = self.control.partial.get();
        if let Some(partial) = partial.filter(|segment| !segment.text.is_empty()) {
            send_server_message(sink, &ServerMessage::Partial(partial)).await?;
        }
        let error = frame_error(code, "Failed to finish transcription.");
        send_server_message(sink, &error).await?;
        sink.send(close_frame(1011, "final transcription failed"))
            .await?;
        Ok(FrameOutcome::Break)
    }

    /// On shutdown or expiry, send Final even for an empty stream. Report failures
    /// before best-effort Close because a stalled write can exhaust the drain deadline.
    pub(super) async fn flush_and_final(&mut self, sink: &mut WsSink) -> Result<()> {
        let segment = match self.decoder.as_mut() {
            Some(work) => self.engine.flush_truncated(&mut work.state),
            None => TranscriptSegment::empty_truncated_final(),
        };
        send_server_message(sink, &ServerMessage::Final(segment))
            .await
            .inspect_err(|error| tracing::warn!(%error, "WebSocket Final write failed"))
    }
}

#[cfg(test)]
mod tests;
