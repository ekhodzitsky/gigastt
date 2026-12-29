//! Keep reading the socket while a blocking decode owns the streaming state.

use axum::extract::ws::{Message, WebSocket};
use futures_util::{Stream, StreamExt};
use std::sync::{Arc, atomic::AtomicBool};
use tokio_util::sync::CancellationToken;

/// At the eight-message or one-frame threshold, read once more for Close.
/// If that read brings data, keep it in order and pause until checkout.
/// Backpressure then bounds the buffer to nine messages and two frame sizes.
pub(super) async fn before_ready(
    socket: &mut WebSocket,
    early: &mut Vec<Message>,
    mut budget: usize,
) {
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
