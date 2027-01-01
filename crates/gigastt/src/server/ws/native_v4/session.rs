//! Admission, keepalive and one ordered stream of PCM packets per connection.
use super::super::{
    FAR_FUTURE, WS_PING_INTERVAL_SECS,
    frames::{StreamAbort, StreamControl, WsSink, await_decode},
    incoming::Incoming,
    keepalive_should_close, session_deadline,
};
use super::{
    NativeSession, NativeState, Problem, Selection,
    protocol::{Command, command},
    publication::Snapshot,
    transport::{close, pcm16, send},
};
use crate::server::{config::pool_retry_after_ms, json_text, transcription_control::AbortOnDrop};
use axum::extract::ws::{Message, WebSocket};
use futures_util::StreamExt;
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
use tokio::time::{Instant, interval, sleep_until, timeout};

// The blocking worker owns both resources, even if the socket closes.
struct Leased {
    session: NativeSession,
    _permit: tokio::sync::OwnedSemaphorePermit,
}
struct Connection<'a> {
    state: &'a NativeState,
    selection: Selection,
    incoming: Incoming,
    sink: WsSink,
    abort: Arc<AtomicBool>,
    deadline: Instant,
    snapshot: Snapshot,
}

impl NativeState {
    pub(super) async fn run(&self, socket: WebSocket, selection: Selection) -> anyhow::Result<()> {
        let (mut sink, source) = socket.split();
        let abort = Arc::new(AtomicBool::new(false));
        let _abort = AbortOnDrop(abort.clone());
        let incoming = Incoming::new(source, abort.clone());
        let Some(leased) = self.admit(&mut sink, &incoming, selection).await? else {
            return Ok(());
        };
        send(&mut sink, self.ready(selection)).await?;
        Connection {
            state: self,
            selection,
            incoming,
            sink,
            abort,
            deadline: session_deadline(self.runtime.limits.max_session_secs),
            snapshot: Snapshot::new(selection.style),
        }
        .stream(leased)
        .await
    }

    async fn admit(
        &self,
        sink: &mut WsSink,
        incoming: &Incoming,
        selection: Selection,
    ) -> anyhow::Result<Option<Leased>> {
        let limits = &self.runtime.limits;
        let wait = Duration::from_secs(limits.pool_checkout_timeout_secs);
        let slots = self.slots.clone();
        tokio::select! {
            biased;
            _ = self.runtime.shutdown.cancelled() => close(sink, 1001, "server shutdown").await,
            _ = incoming.closed.cancelled() => (),
            result = timeout(wait, slots.acquire_owned()) => match result {
                Ok(Ok(permit)) => return Ok(Some(Leased { session: self.engine.start(selection)?, _permit: permit })),
                Ok(Err(_)) => (),
                Err(_) => {
                    Problem::new("timeout", "Server busy, try again later")
                        .send(sink, Some(pool_retry_after_ms(limits))).await?;
                    close(sink, 1013, "server busy").await;
                }
            }
        }
        Ok(None)
    }

    fn ready(&self, s: Selection) -> Message {
        let model = format!(
            "{}-{}-{}-fp32-streaming",
            s.family().replace('_', "-"),
            s.head.as_str(),
            s.style.as_str()
        );
        let limits = &self.runtime.limits;
        let ready = json!({
            "type":"ready","model":model,"sample_rate":16000,"version":s.protocol_version(),
            "min_protocol_version":"1.0","supported_rates":[16000],
            "max_session_secs":limits.max_session_secs,"idle_timeout_secs":limits.idle_timeout_secs,
            "native_v4":self.capability_for(s)
        });
        Message::Text(json_text(&ready).into())
    }
}

impl Connection<'_> {
    async fn publish(
        &mut self,
        leased: Leased,
        packet: super::V4StreamingPacket,
        last: bool,
    ) -> anyhow::Result<Option<Leased>> {
        if self.state.runtime.shutdown.is_cancelled() {
            close(&mut self.sink, 1001, "server shutdown").await;
            return Ok(None);
        }
        if self.abort.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let confidence = leased.session.evidence_confidence(self.selection.style);
        if let Some(text) = self.snapshot.publication(packet, last, confidence)? {
            send(&mut self.sink, Message::Text(text.into())).await?;
        }
        if !last {
            return Ok(Some(leased));
        }
        close(&mut self.sink, 1000, "finished").await;
        Ok(None)
    }
    async fn stream(&mut self, mut leased: Leased) -> anyhow::Result<()> {
        let idle_error = Problem::new("idle_timeout", "Idle timeout");
        let idle = Duration::from_secs(self.state.runtime.limits.idle_timeout_secs);
        let mut idle_deadline = next_idle_deadline(idle);
        let mut ping = interval(Duration::from_secs(WS_PING_INTERVAL_SECS));
        ping.tick().await;
        let mut unanswered = 0;
        loop {
            let sink = &mut self.sink;
            let frame = tokio::select! {
                biased;
                _ = self.state.runtime.shutdown.cancelled() => {
                    close(sink, 1001, "server shutdown").await;
                    return Ok(());
                }
                _ = self.incoming.closed.cancelled() => return Ok(()),
                _ = sleep_until(self.deadline) => return Problem::LIMIT.finish(sink, 1008, "session limit").await,
                _ = ping.tick() => {
                    if keepalive_should_close(unanswered) {
                        close(sink, 1008, "ping timeout").await;
                        return Ok(());
                    }
                    unanswered += 1;
                    send(sink, Message::Ping(Vec::new().into())).await?;
                    continue;
                }
                _ = sleep_until(idle_deadline) => return idle_error.finish(sink, 1008, "idle timeout").await,
                frame = self.incoming.rx.recv() => frame,
            };
            unanswered = 0;
            idle_deadline = next_idle_deadline(idle);
            let Some(Ok(frame)) = frame else {
                return Ok(());
            };
            let Some(next) = self.handle_frame(leased, frame).await? else {
                return Ok(());
            };
            leased = next;
        }
    }

    async fn handle_frame(
        &mut self,
        leased: Leased,
        frame: Message,
    ) -> anyhow::Result<Option<Leased>> {
        let input = match frame {
            Message::Binary(data) => {
                pcm16(&data, self.state.max_bytes()).map_err(|e| (e, "invalid audio"))
            }
            Message::Text(text) => match command(&text, self.selection, self.snapshot.started()) {
                Ok(Command::Configure) => return Ok(Some(leased)),
                Ok(Command::Stop) => Ok(Vec::new()),
                Err(e) => Err((e, "invalid configure")),
            },
            Message::Ping(_) | Message::Pong(_) => return Ok(Some(leased)),
            Message::Close(_) => return Ok(None),
        };
        match input {
            Ok(pcm) => self.decode(leased, pcm).await,
            Err((e, reason)) => {
                e.finish(&mut self.sink, 1008, reason).await?;
                Ok(None)
            }
        }
    }

    async fn decode(
        &mut self,
        mut leased: Leased,
        pcm: Vec<f32>,
    ) -> anyhow::Result<Option<Leased>> {
        // Empty binary frames are rejected by pcm16. Only Stop flushes the decoder.
        let last = pcm.is_empty();
        let abort = self.abort.clone();
        let runtime = &self.state.runtime;
        let worker = runtime.tracker.spawn_blocking(move || {
            let result = leased.session.push_pcm(&pcm, last, Some(&abort));
            (leased, result)
        });
        let control = StreamControl {
            partial: (),
            abort: &self.abort,
            shutdown: &runtime.shutdown,
            disconnected: &self.incoming.closed,
            deadline: self.deadline,
            timeout_secs: runtime.limits.inference_timeout_secs,
        };
        match await_decode(worker, &control).await {
            Ok(Ok((session, Ok(packet)))) => return self.publish(session, packet, last).await,
            Ok(Ok((_, Err(e)))) => {
                Problem::inference(e.code())
                    .finish(&mut self.sink, 1011, "stream failed")
                    .await?
            }
            Ok(Err(_)) => {
                Problem::new("inference_panic", "Native v4 inference worker failed")
                    .finish(&mut self.sink, 1011, "stream ended")
                    .await?
            }
            Err(e) => self.ended(e).await?,
        }
        Ok(None)
    }

    async fn ended(&mut self, reason: StreamAbort) -> anyhow::Result<()> {
        let problem = match reason {
            StreamAbort::Cancelled => return Ok(()),
            StreamAbort::Shutdown => {
                close(&mut self.sink, 1001, "server shutdown").await;
                return Ok(());
            }
            StreamAbort::Timeout => {
                Problem::new("inference_timeout", "Native v4 inference timed out")
            }
            StreamAbort::SessionLimit => Problem::LIMIT,
        };
        problem.finish(&mut self.sink, 1011, "stream ended").await
    }
}
fn next_idle_deadline(idle: Duration) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    now.checked_add(idle).unwrap_or(now + FAR_FUTURE)
}
