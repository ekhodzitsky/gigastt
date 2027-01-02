//! One blocking decode loop for native and OpenAI file streams.
use super::{StreamError, StreamWatchdog, decode_next, sse_data_payload};
use crate::server::openai::{OpenAIStreamAssembler, sse_delta_payload, sse_done_payload};
use gigastt_core::inference::{
    CommitPolicy, Engine, SessionTriplet, StreamingState, TranscriptSegment, TranscriptSnapshot,
    audio::AudioChunks,
};
use std::sync::Arc;

type NativeItem = Result<TranscriptSegment, StreamError>;

pub(in crate::server::http) enum Output<'a> {
    Native(CommitPolicy, &'a dyn Fn(NativeItem) -> bool),
    OpenAi(OpenAIStreamAssembler, &'a dyn Fn(String) -> bool),
}

// Keep per-endpoint tracing filters after sharing the producer.
macro_rules! log_stream {
    ($output:expr, $level:ident, $fmt:literal $(, $error:expr)?) => {
        match $output {
            Output::Native(..) => tracing::$level!(target: super::LOG_TARGET, $fmt, "SSE" $(, $error)?),
            Output::OpenAi(..) => tracing::$level!(target: super::super::openai_api::LOG_TARGET, $fmt, "OpenAI SSE" $(, $error)?),
        }
    };
}

impl Output<'_> {
    fn segment(&mut self, segment: TranscriptSegment) -> bool {
        match self {
            Self::Native(_, send) => send(Ok(segment)),
            Self::OpenAi(asm, send) => asm
                .push_segment(&segment.text, segment.is_final)
                .is_none_or(|delta| send(sse_delta_payload(&delta))),
        }
    }

    fn finish(&mut self, segment: Option<TranscriptSegment>) {
        if let Some(segment) = segment
            && !self.segment(segment)
        {
            return;
        }
        if let Self::OpenAi(asm, send) = self
            && send(sse_done_payload(asm.text()))
        {
            send("[DONE]".into());
        }
    }
}

pub(super) struct Producer<'a> {
    pub engine: &'a Engine,
    pub reservation: &'a mut SessionTriplet,
    pub watchdog: &'a StreamWatchdog,
    pub partial: &'a Arc<TranscriptSnapshot>,
}

impl Producer<'_> {
    pub(super) fn run(&mut self, chunks: AudioChunks, mut output: Output<'_>) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.decode(chunks, &mut output);
        }));
        if result.is_err() {
            log_stream!(
                output,
                error,
                "Panic in {} inference task — triplet recovered"
            );
            let message = "Inference failed unexpectedly.";
            self.fail(&mut output, "inference_panic", message);
        }
    }

    fn decode(&mut self, mut chunks: AudioChunks, output: &mut Output<'_>) {
        let mut state = self.engine.create_state(false);
        let message = match output {
            Output::Native(policy, _) => {
                state.commit_policy = *policy;
                "Transcription failed. Please check audio format."
            }
            Output::OpenAi(..) => "Transcription failed.",
        };
        state.abort = Some(self.watchdog.abort_flag());
        state.partial = Some(self.partial.clone());
        while !self.watchdog.is_cancelled() {
            match decode_next(&mut chunks, self.watchdog, message, |chunk| {
                self.engine
                    .process_chunk(chunk, &mut state, self.reservation)
            }) {
                Ok(None) => return self.finish(&mut state, output),
                Err((code, message)) => return self.fail(output, code, message),
                Ok(Some(segments)) => {
                    if !segments.into_iter().all(|segment| output.segment(segment)) {
                        return;
                    }
                }
            }
        }
        log_stream!(output, info, "{} transcription cancelled by shutdown");
        if let Output::Native(_, send) = output
            && self.watchdog.claim_finish()
        {
            send(Ok(self.engine.flush_truncated(&mut state)));
        }
    }

    fn finish(&mut self, state: &mut StreamingState, output: &mut Output<'_>) {
        match self.engine.try_finish_stream(state, self.reservation) {
            Ok(segment) if self.watchdog.claim_finish() => output.finish(segment),
            Ok(_) => {}
            Err(error) => {
                log_stream!(output, error, "Final {} decode failed: {:#}", error);
                self.fail(output, error.code(), "Failed to finish transcription.");
            }
        }
    }

    fn fail(&self, output: &mut Output<'_>, code: &'static str, message: &str) {
        if !self.watchdog.claim_finish() {
            return;
        }
        if let Some(mut segment) = self.partial.get() {
            if matches!(output, Output::OpenAi(..)) {
                segment.is_final = false;
            }
            if !output.segment(segment) {
                return;
            }
        }
        // Terminal deliveries have no retry. The watchdog cancels on a failed send.
        let error = StreamError {
            code,
            message: message.into(),
        };
        match output {
            Output::Native(_, send) => send(Err(error)),
            Output::OpenAi(_, send) => send(sse_data_payload(&Err(error))),
        };
    }
}
