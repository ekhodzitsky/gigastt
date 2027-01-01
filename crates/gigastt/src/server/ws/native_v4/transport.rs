//! Frame decoding and bounded writes, including terminal errors.
use super::super::{close_frame, frames::WsSink};
use super::{Problem, V4_STREAM_MAX_PACKET_SAMPLES};
use crate::server::json_text;
use axum::extract::ws::Message;
use futures_util::{Sink, SinkExt};
use gigastt_core::{inference::audio::parse_pcm16_with_carry, protocol::ServerMessage};
use std::time::Duration;

impl Problem {
    pub(super) const LIMIT: Self = Self::new(
        "max_session_duration_exceeded",
        "Maximum session duration exceeded",
    );
    pub(super) async fn finish(
        self,
        sink: &mut WsSink,
        code: u16,
        reason: &'static str,
    ) -> anyhow::Result<()> {
        self.send(sink, None).await?;
        close(sink, code, reason).await;
        Ok(())
    }
    pub(super) async fn send(
        self,
        sink: &mut WsSink,
        retry_after_ms: Option<u32>,
    ) -> anyhow::Result<()> {
        let error = ServerMessage::Error {
            code: self.code.into(),
            message: self.message.into(),
            retry_after_ms,
        };
        send(sink, Message::Text(json_text(&error).into())).await
    }
}
pub(super) fn pcm16(bytes: &[u8], limit: usize) -> Result<Vec<f32>, Problem> {
    if bytes.len() > limit.min(V4_STREAM_MAX_PACKET_SAMPLES * 2) {
        return Err(Problem::new(
            "payload_too_large",
            "Native v4 audio frame exceeds the negotiated byte limit",
        ));
    }
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        let message = "Native v4 audio frames must contain complete PCM16 samples";
        return Err(Problem::new("invalid_audio", message));
    }
    Ok(parse_pcm16_with_carry(bytes, &mut None))
}

// A peer that stops reading must not retain a streaming state indefinitely.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) async fn send_within<S>(
    sink: &mut S,
    message: Message,
    max: Duration,
) -> anyhow::Result<()>
where
    S: Sink<Message, Error = axum::Error> + Unpin,
{
    tokio::time::timeout(max, sink.send(message)).await??;
    Ok(())
}
pub(super) async fn send(sink: &mut WsSink, message: Message) -> anyhow::Result<()> {
    send_within(sink, message, WRITE_TIMEOUT).await
}
pub(super) async fn close(sink: &mut WsSink, code: u16, reason: &'static str) {
    // A failed Close cannot change the terminal outcome or restart the session.
    drop(send(sink, close_frame(code, reason)).await);
}

impl Problem {
    pub(super) fn inference(code: &str) -> Self {
        match code {
            "audio_too_long" => Self::new(
                "max_session_duration_exceeded",
                "Native v4 audio sample limit exceeded",
            ),
            "cancelled" => Self::new("cancelled", "Native v4 transcription cancelled"),
            _ => Self::new("inference_error", "Native v4 inference failed"),
        }
    }
}
