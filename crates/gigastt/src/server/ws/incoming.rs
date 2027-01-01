//! Keep reading the socket while a blocking decode owns the streaming state.

use super::{SocketAddr, checkout_error, close_socket, http, notify_terminal};
use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, Stream, StreamExt};
use gigastt_core::inference::{Engine, SessionTriplet};
use std::sync::{Arc, atomic::AtomicBool};
use tokio_util::sync::CancellationToken;

/// A session keeps the engine whose pool provided its slot, even across reloads.
pub(super) struct AdmittedSession {
    pub(super) engine: Arc<Engine>,
    pub(super) reservation: gigastt_core::inference::OwnedReservation<SessionTriplet>,
}

impl AdmittedSession {
    pub(super) async fn reserve(engine: Arc<Engine>) -> anyhow::Result<Self> {
        let reservation = super::super::checkout::reserve(&engine.pool).await?;
        Ok(Self {
            engine,
            reservation,
        })
    }
}

pub(super) async fn admit(
    mut socket: WebSocket,
    peer: SocketAddr,
    state: &http::AppState,
    max_bytes: usize,
) -> Option<(WebSocket, Vec<Message>, AdmittedSession)> {
    let checkout_start = std::time::Instant::now();
    let mut early = Vec::new();
    let timeout = std::time::Duration::from_secs(state.limits.load().pool_checkout_timeout_secs);
    let reserve = AdmittedSession::reserve(state.engine.load_full());
    let checkout = tokio::select! {
        biased;
        _ = state.shutdown.cancelled() => {
            close_socket(&mut socket.split().0, 1001, "server shutdown").await;
            return None;
        }
        result = tokio::time::timeout(timeout, reserve) => result,
        _ = before_ready(&mut socket, &mut early, max_bytes) => {
            // Best-effort flush of the automatic Close reply after dropping checkout.
            drop(futures_util::FutureExt::now_or_never(socket.flush()));
            return None;
        }
    };
    if let (Some(reg), Ok(Ok(_)) | Err(_)) = (&state.metrics_registry, &checkout) {
        let elapsed = checkout_start.elapsed().as_secs_f64();
        reg.histogram_record("gigastt_pool_checkout_duration_seconds", &[], elapsed);
    }
    match checkout {
        Ok(Ok(guard)) => Some((socket, early, guard)),
        failure => {
            let error = checkout_error(state, peer, failure.is_err());
            notify_terminal(&mut socket.split().0, error).await;
            None
        }
    }
}

/// At the eight-message or one-frame threshold, read once more for Close.
/// If that read brings data, keep it in order and pause until checkout.
/// Backpressure then bounds the buffer to nine messages and two frame sizes.
async fn before_ready(socket: &mut WebSocket, early: &mut Vec<Message>, mut budget: usize) {
    while early.len() <= 8 {
        let Some(Ok(frame)) = socket.recv().await else {
            return;
        };
        let bytes = match &frame {
            Message::Close(_) => return,
            Message::Binary(data) => data.len(),
            Message::Text(text) => text.len(),
            Message::Ping(_) | Message::Pong(_) => continue,
        };
        early.push(frame);
        let Some(remaining) = budget.checked_sub(bytes) else {
            break;
        };
        budget = remaining;
    }
    std::future::pending().await
}

pub(super) struct Incoming {
    pub rx: tokio::sync::mpsc::Receiver<Result<Message, axum::Error>>,
    pub closed: CancellationToken,
    reader: tokio::task::JoinHandle<()>,
}

impl Incoming {
    pub fn new(
        mut source: impl Stream<Item = Result<Message, axum::Error>> + Send + Unpin + 'static,
        abort: Arc<AtomicBool>,
    ) -> Self {
        // One pending message preserves backpressure and bounds extra memory
        // to two maximum-sized frames (queued + currently being sent).
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let closed = CancellationToken::new();
        let disconnected = closed.clone();
        let reader = tokio::spawn(async move {
            let _abort = super::super::transcription_control::AbortOnDrop(abort.clone());
            while let Some(message) = source.next().await {
                let terminal = matches!(&message, Ok(Message::Close(_)) | Err(_));
                if terminal {
                    abort.store(true, std::sync::atomic::Ordering::Relaxed);
                    disconnected.cancel();
                }
                if tx.send(message).await.is_err() || terminal {
                    break;
                }
            }
            disconnected.cancel();
        });
        Self { rx, closed, reader }
    }
}

impl Drop for Incoming {
    fn drop(&mut self) {
        self.reader.abort();
    }
}
