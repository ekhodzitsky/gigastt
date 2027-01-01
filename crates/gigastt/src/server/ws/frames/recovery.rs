//! Recovery keeps session settings and cancellation handles, never decoder buffers.
use super::*;

pub(super) fn transfer_session_settings(old: &mut StreamingState, fresh: &mut StreamingState) {
    fresh.punctuation = old.punctuation;
    fresh.itn = old.itn;
    fresh.endpoint_mode = old.endpoint_mode;
    fresh.endpoint_silence = old.endpoint_silence;
    fresh.commit_policy = old.commit_policy;
    fresh.abort = old.abort.take();
    fresh.partial = old.partial.take();
}

#[cfg(feature = "diarization-runtime")]
pub(super) fn reconfigure_before_audio(old: &mut StreamingState, fresh: &mut StreamingState) {
    transfer_session_settings(old, fresh);
    // Before audio the endpointer carries only settings. Never move it on panic recovery.
    fresh.vad_endpointer = old.vad_endpointer.take();
}

impl Decoder {
    pub(super) fn reset(&mut self, engine: &Engine) {
        let mut fresh = engine.create_state(false);
        transfer_session_settings(&mut self.state, &mut fresh);
        self.state = fresh;
    }
}

impl Session<'_> {
    pub(super) async fn recover(
        &mut self,
        sink: &mut WsSink,
        mut work: Decoder,
    ) -> Result<FrameOutcome> {
        let peer = self.peer;
        tracing::error!(target: LOG_TARGET, %peer, "WS inference panic, triplet recovered and state reset");
        work.reset(&self.engine);
        self.decoder = Some(work);
        let error = frame_error(
            "inference_panic",
            "Inference failed unexpectedly. Session reset.",
        );
        send_server_message(sink, &error).await?;
        Ok(FrameOutcome::Continue)
    }
}

fn abort_error(code: &str, message: &'static str, status: u16) -> (ServerMessage, WsMessage) {
    (frame_error(code, message), close_frame(status, message))
}

pub(super) async fn send_abort(
    sink: &mut WsSink,
    control: &StreamControl<'_>,
    reason: StreamAbort,
) -> Result<FrameOutcome> {
    let partial = control.partial.get().map(ServerMessage::Partial);
    if let Some(message) = &partial {
        send_server_message(sink, message).await?;
    }
    if matches!(reason, StreamAbort::Shutdown | StreamAbort::SessionLimit) {
        // Restore committed text before clients stop reading at the error.
        let segment = match partial {
            Some(ServerMessage::Partial(segment)) => segment.into_truncated_final(),
            _ => TranscriptSegment::empty_truncated_final(),
        };
        send_server_message(sink, &ServerMessage::Final(segment)).await?;
    }
    let (error, close) = match reason {
        StreamAbort::Timeout => abort_error("inference_timeout", "Inference timed out.", 1001),
        StreamAbort::SessionLimit => abort_error(
            "max_session_duration_exceeded",
            "Maximum session duration exceeded",
            1008,
        ),
        StreamAbort::Cancelled | StreamAbort::Shutdown => {
            abort_error("cancelled", "Transcription cancelled.", 1001)
        }
    };
    send_server_message(sink, &error).await?;
    sink.send(close).await?;
    Ok(FrameOutcome::Break)
}
