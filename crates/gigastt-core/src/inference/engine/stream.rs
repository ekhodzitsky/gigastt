//! Session setup, chunk admission and terminal publication.
use super::*;

mod finish;
mod slide;
mod window;

// Keep tracing filters stable when a stage moves into a child module.
const STREAM_TARGET: &str = module_path!();

fn stream_abort(state: &StreamingState) -> impl Fn() -> bool + Sync + '_ {
    let abort = state.abort.as_ref();
    move || abort.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
}

#[derive(Default)]
pub(crate) struct WindowDecodeOutcome {
    endpoint: bool,
    vetoed: bool,
}
impl Engine {
    /// Whether a speaker model was found at boot. Its session loads on first use.
    #[cfg(feature = "diarization-runtime")]
    pub fn has_speaker_encoder(&self) -> bool {
        self.speaker_encoder.is_some()
    }

    #[cfg(feature = "diarization-runtime")]
    fn stream_diarization(&self, enabled: bool) -> Option<diarization::StreamingDiarizationState> {
        if !enabled {
            return None;
        }
        let Some(lazy) = self.speaker_encoder.as_ref() else {
            tracing::warn!(
                "diarization_enabled=true ignored: wespeaker model not present at engine boot"
            );
            return None;
        };
        lazy.get_or_load()
            .and_then(|enc| diarization::open_streaming(&enc))
    }

    /// Create a fresh streaming state for a new connection.
    ///
    /// Enabling diarization loads the speaker encoder on first use. Without
    /// the feature or speaker model, a warning is logged and the session
    /// proceeds without speaker labels.
    pub fn create_state(&self, diarization_enabled: bool) -> StreamingState {
        #[cfg(feature = "diarization-runtime")]
        let diarization_state = self.stream_diarization(diarization_enabled);
        #[cfg(not(feature = "diarization-runtime"))]
        if diarization_enabled {
            tracing::warn!(
                "diarization_enabled=true ignored: build lacks the `diarization` feature"
            );
        }

        StreamingState {
            commit_policy: CommitPolicy::Auto,
            abort: None,
            partial: None,
            failed: false,
            decoder: DecoderState::new(self.tokenizer.blank_id()),
            audio_buffer: Vec::new(),
            assembler: TranscriptAssembler::new(),
            window_start_samples: 0,
            context_samples: 0,
            pending_samples: 0,
            resampler: None,
            mel_fft_input: Vec::new(),
            mel_power: Vec::new(),
            mel_output: Vec::new(),
            resample_output_buf: Vec::new(),
            vad_endpointer: self
                .vad
                .as_ref()
                .map(|_| crate::vad::VadEndpointer::new(&self.vad_config)),
            punctuation: None,
            itn: None,
            endpoint_mode: self.endpoint_mode,
            endpoint_silence: self.endpoint_silence,
            agreed_prefix: 0,
            cap_streak: 0,
            #[cfg(feature = "diarization-runtime")]
            diarization_state,
        }
    }

    fn window_at_cap(&self, state: &StreamingState) -> bool {
        state.audio_buffer.len() >= self.stream_max_window_samples
    }

    // Diarization and VAD both see every chunk, even between decoder strides.
    // A VAD error leaves the cap as the backstop until detection recovers.
    fn append_chunk(&self, state: &mut StreamingState, samples: &[f32]) -> bool {
        #[cfg(feature = "diarization-runtime")]
        if let Some(dia) = state.diarization_state.as_mut() {
            diarization::feed_chunk(dia, samples);
        }

        // A cap triggers a slide rather than bounding memory. An unstable prefix
        // can retain audio beyond it (see docs/stream-retention.md).
        state.audio_buffer.extend_from_slice(samples);
        state.pending_samples += samples.len();

        let (Some(vad), Some(ep)) = (self.vad.as_ref(), state.vad_endpointer.as_mut()) else {
            return false;
        };
        match ep.push(vad, samples) {
            Ok(fired) => fired,
            Err(e) => {
                tracing::warn!("VAD endpoint detection failed: {e:#}");
                false
            }
        }
    }

    fn should_decode(&self, state: &StreamingState, over_cap: bool, vad_endpoint: bool) -> bool {
        // The offline Conformer needs the whole window for left context. Gate on
        // NEW samples since the last decode to avoid re-running every packet.
        // Stable-prefix saturation still waits for a stride; forcing each cap
        // would decode up to eight times as often.
        let cap_forces_decode = over_cap && !self.stable_prefix_enabled(state);
        let decode_stride = STREAM_DECODE_STRIDE_SAMPLES;
        #[cfg(test)]
        let decode_stride = super::live_probe::stride(decode_stride);
        if state.pending_samples < decode_stride && !cap_forces_decode && !vad_endpoint {
            return false;
        }
        // Even a sub-frame buffer must flush its assembler at an endpoint or cap.
        state.audio_buffer.len() >= N_FFT || vad_endpoint || over_cap
    }

    /// Process a chunk of 16kHz f32 audio samples and return any new transcript segments.
    ///
    /// Returns [`TranscriptSegment`] with `is_final == false` during speech (Partial),
    /// and `is_final == true` only on a **true utterance endpoint**:
    ///
    /// - decoder blank-run (~600 ms) when no VAD and [`EndpointMode::Auto`];
    /// - VAD trailing silence when a VAD is attached (and mode is not `Manual`);
    /// - never on the ~2.5 s encoder window cap (cap commits a stable prefix and
    ///   emits a non-final partial so voice assistants do not treat a slide as
    ///   "command complete").
    ///
    /// Streaming state (LSTM hidden/cell, leftover audio, accumulated text) is
    /// maintained in `state`.
    ///
    /// # Errors
    ///
    /// Returns [`GigasttError::Inference`] if the ONNX runtime fails.
    pub fn process_chunk(
        &self,
        samples: &[f32],
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
    ) -> Result<Vec<TranscriptSegment>, GigasttError> {
        if state.abort_requested() {
            self.fail_stream(state);
            return Err(GigasttError::Cancelled);
        }
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let vad_endpoint = self.append_chunk(state, samples);
        let over_cap = self.window_at_cap(state);
        if !self.should_decode(state, over_cap, vad_endpoint) {
            return Ok(Vec::new());
        }
        let decoded = self.decode_window(state, triplet);
        self.publish_stream_partial(state);
        if state.abort_requested() {
            state.failed = true;
            return Err(GigasttError::Cancelled);
        }
        let outcome = decoded.map_err(|e| GigasttError::Inference { source: e.into() })?;
        state.pending_samples = 0;
        if outcome.vetoed {
            if over_cap {
                Self::slide_uncommitted_speech_window(state);
            }
            return Ok(vec![]);
        }
        self.publish_chunk(state, outcome.endpoint, vad_endpoint)
    }

    fn publish_chunk(
        &self,
        state: &mut StreamingState,
        decoder_endpoint: bool,
        vad_endpoint: bool,
    ) -> Result<Vec<TranscriptSegment>, GigasttError> {
        let ts = now_timestamp();
        // Only an utterance endpoint signals completion to voice assistants.
        if Self::speech_endpoint(
            state.endpoint_mode,
            decoder_endpoint,
            vad_endpoint,
            state.vad_endpointer.is_some(),
        ) {
            let reason = if vad_endpoint {
                EndpointReason::Vad
            } else {
                EndpointReason::Blank
            };
            let seg = self
                .finalize_stream_segment(state, ts, reason)
                .inspect_err(|_| self.fail_stream(state))?;
            Self::slide_streaming_window(state);
            if seg.text.trim().is_empty() {
                return Ok(Vec::new());
            }
            return Ok(vec![seg]);
        }
        if self.window_at_cap(state) {
            self.commit_and_slide(state);
            self.publish_stream_partial(state);
        }
        if state.assembler.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![self.stream_partial(state, ts)])
    }

    /// Whether this decode should close the utterance (`final` / `speech_final`).
    ///
    /// Pure helper so endpoint policy is unit-testable without ONNX.
    pub(crate) fn speech_endpoint(
        mode: EndpointMode,
        decoder_blank_endpoint: bool,
        vad_endpoint: bool,
        vad_attached: bool,
    ) -> bool {
        let decoder_endpoint = decoder_blank_endpoint && !vad_attached;
        match mode {
            EndpointMode::Auto => decoder_endpoint || vad_endpoint,
            // Assistant: only VAD silence (when attached). Blank-run alone is too
            // aggressive for multi-word voice commands.
            EndpointMode::Assistant => vad_endpoint,
            EndpointMode::Manual => false,
        }
    }

    fn publish_stream_partial(&self, state: &StreamingState) {
        if let Some(partial) = &state.partial {
            partial.store(self.stream_partial(state, now_timestamp()));
        }
    }

    fn fail_stream(&self, state: &mut StreamingState) {
        state.failed = true;
        self.publish_stream_partial(state);
    }
    fn stable_prefix_enabled(&self, state: &StreamingState) -> bool {
        self.stream_stable_prefix || state.commit_policy == CommitPolicy::StablePrefix
    }
}
