//! Re-decode a retained window, confirm its endpoint, then replace the live tail.
#[cfg(test)]
use super::super::live_probe;
use super::super::speech_admission::CtcObservation;
use super::*;

struct Hypothesis {
    tail: Vec<WordInfo>,
    decoded: usize,
    endpoint: bool,
    consecutive_blanks: usize,
}

impl Engine {
    /// Re-decode the whole retained window from a fresh decoder state and update
    /// the assembler with the context-suppressed tail. Returns whether the
    /// decoder detected an endpoint. Shared by [`Engine::process_chunk`]
    /// (strided) and [`Engine::finish_stream`] (forced at end of stream).
    pub(crate) fn decode_window(
        &self,
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
    ) -> anyhow::Result<WindowDecodeOutcome> {
        self.decode_window_inner(state, triplet, true)
    }

    pub(super) fn decode_window_inner(
        &self,
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
        confirm_automatic_endpoint: bool,
    ) -> anyhow::Result<WindowDecodeOutcome> {
        if state.abort_requested() {
            state.failed = true;
            return Ok(WindowDecodeOutcome::default());
        }
        #[cfg(test)]
        live_probe::window(state);
        let num_frames = self.stream_mel(state);
        if num_frames == 0 {
            return Ok(WindowDecodeOutcome::default());
        }
        let admission = self.empty_speech_observation(state, num_frames)?;
        if state.abort_requested() {
            return Ok(WindowDecodeOutcome::default());
        }
        if admission.is_some_and(|obs| obs.all_blank) {
            return Ok(WindowDecodeOutcome {
                endpoint: false,
                vetoed: true,
            });
        }
        let hypothesis = self.stream_hypothesis(state, triplet, num_frames)?;
        // Confirm only a real automatic endpoint before changing the assembler.
        let confirmed = if self.should_confirm(state, &hypothesis, confirm_automatic_endpoint) {
            let confirmed = self.confirm_endpoint(state, num_frames, admission)?;
            let Some(confirmed) = confirmed else {
                return Ok(WindowDecodeOutcome::default());
            };
            confirmed
        } else {
            true
        };
        Ok(Self::apply_hypothesis(state, hypothesis, confirmed))
    }

    fn stream_mel(&self, state: &mut StreamingState) -> usize {
        #[cfg(test)]
        live_probe::begin_stage();
        let mel_start = std::time::Instant::now();
        let num_frames = self.features.compute_mel(
            &state.audio_buffer,
            &mut state.mel_fft_input,
            &mut state.mel_power,
            &mut state.mel_output,
        );
        #[cfg(test)]
        live_probe::stage("mel", mel_start.elapsed());
        tracing::debug!(target: STREAM_TARGET,
            elapsed_us = mel_start.elapsed().as_micros() as u64,
            "mel_compute"
        );
        num_frames
    }

    fn stream_hypothesis(
        &self,
        state: &StreamingState,
        triplet: &mut SessionTriplet,
        num_frames: usize,
    ) -> anyhow::Result<Hypothesis> {
        // The cumulative origin keeps the frame offset drift-free. Overlapping
        // windows always decode fresh to avoid double-conditioning the LSTM.
        let frame_offset = state.window_start_samples / (HOP_LENGTH * ENCODER_SUBSAMPLING);
        let mut decoder_state = DecoderState::new(self.tokenizer.blank_id());
        decoder_state.endpoint_blank_threshold = state.endpoint_silence.frames();
        // Streaming always uses the boot biaser. Per-request overrides apply to files.
        let cancelled = stream_abort(state);
        let input = InferenceWindow {
            features: &state.mel_output,
            num_frames,
            frame_offset,
            low_latency: true,
            biaser: self.biaser.as_ref(),
            abort: Some(&cancelled),
            token_frame_limit: None,
        };
        let (all_words, endpoint) = self.run_inference(triplet, &mut decoder_state, input)?;
        Ok(Hypothesis {
            decoded: all_words.len(),
            tail: self.live_tail(state, all_words, frame_offset),
            endpoint,
            consecutive_blanks: decoder_state.consecutive_blanks,
        })
    }

    fn live_tail(
        &self,
        state: &StreamingState,
        words: Vec<WordInfo>,
        frame_offset: usize,
    ) -> Vec<WordInfo> {
        let start = frame_offset as f64 * SECONDS_PER_FRAME;
        let boundary = start + state.context_samples as f64 / 16000.0;
        let stable = self.stable_prefix_enabled(state);
        let covered = if stable && self.variant.is_ctc() {
            let origin = state.window_start_samples;
            state.assembler.covered_committed_prefix_len(
                &words,
                origin..origin.saturating_add(state.audio_buffer.len()),
                boundary,
            )
        } else {
            0
        };
        // Stable commits suppress only fully covered words. A veto slide can
        // leave uncommitted audio at a positive origin with zero left context.
        let veto_slide = self.speech_admission_attached()
            && state.assembler.is_empty()
            && state.context_samples == 0;
        let retain = |word: &WordInfo| {
            if stable {
                veto_slide || boundary <= 0.0 || word.end > boundary + f64::EPSILON
            } else {
                word.start + f64::EPSILON >= boundary
            }
        };
        let mut tail: Vec<_> = words.into_iter().skip(covered).filter(retain).collect();
        if stable && covered == 0 {
            Self::dedup_seam(state, &mut tail, boundary);
        }
        tail
    }

    // A covered prefix already consumed the previous occurrence. Removing
    // another word there could delete a genuine repeat. Elsewhere suppress
    // a same-word re-emission within one frame-scale window of the boundary.
    fn dedup_seam(state: &StreamingState, tail: &mut Vec<WordInfo>, boundary: f64) {
        if let Some(last) = state.assembler.committed_last()
            && let Some(first) = tail.first()
            && first.word == last.word
            && first.start < boundary + 0.1
        {
            tail.remove(0);
        }
    }

    fn should_confirm(
        &self,
        state: &StreamingState,
        hypothesis: &Hypothesis,
        automatic: bool,
    ) -> bool {
        let trailing_blank_proposal = !state.abort_requested()
            && (state.assembler.committed_last().is_some() || !hypothesis.tail.is_empty())
            && hypothesis.consecutive_blanks >= state.endpoint_silence.frames();
        automatic
            && state.endpoint_mode == EndpointMode::Auto
            && state.vad_endpointer.is_none()
            && self.speech_admission_attached()
            && !state.abort_requested()
            && (hypothesis.endpoint || trailing_blank_proposal)
    }

    fn confirm_endpoint(
        &self,
        state: &mut StreamingState,
        num_frames: usize,
        admission: Option<CtcObservation>,
    ) -> anyhow::Result<Option<bool>> {
        #[cfg(feature = "__internals")]
        let reused = admission.is_some();
        let observation = match admission {
            Some(observation) => Ok(Some(observation)),
            None => self.observe_ctc_window(state, num_frames, "endpoint"),
        }
        .and_then(|observation| observation.context("CTC endpoint observation unavailable"))
        .inspect_err(|_| {
            state.failed = true;
        })?;
        if state.abort_requested() {
            state.failed = true;
            return Ok(None);
        }
        let endpoint_confirmed = observation.trailing_blanks >= state.endpoint_silence.frames();
        #[cfg(feature = "__internals")]
        tracing::info!(target: STREAM_TARGET,
            window_start_samples = state.window_start_samples,
            window_samples = state.audio_buffer.len(),
            reused,
            trailing_blanks = observation.trailing_blanks,
            threshold = state.endpoint_silence.frames(),
            confirmed = endpoint_confirmed,
            "speech_endpoint_confirmation"
        );
        Ok(Some(endpoint_confirmed))
    }

    fn apply_hypothesis(
        state: &mut StreamingState,
        hypothesis: Hypothesis,
        confirmed: bool,
    ) -> WindowDecodeOutcome {
        Self::update_live_tail(state, hypothesis.tail, hypothesis.decoded);
        // An all-blank window after a slide can finish previously committed
        // words. An empty utterance cannot endpoint; CTC leaves this count zero.
        let trailing_blank_endpoint = !state.abort_requested()
            && !state.assembler.is_empty()
            && hypothesis.consecutive_blanks >= state.endpoint_silence.frames();
        WindowDecodeOutcome {
            endpoint: (hypothesis.endpoint || trailing_blank_endpoint) && confirmed,
            vetoed: false,
        }
    }

    #[cfg_attr(
        not(feature = "diarization-runtime"),
        allow(unused_mut, reason = "Only diarization writes speaker labels")
    )]
    fn update_live_tail(state: &mut StreamingState, mut tail: Vec<WordInfo>, decoded: usize) {
        // Only the text-equal prefix is stable across consecutive hypotheses.
        let agreed = state
            .assembler
            .live_words()
            .iter()
            .zip(tail.iter())
            .take_while(|(a, b)| a.word == b.word)
            .count();
        state.agreed_prefix = agreed;

        tracing::debug!(target: STREAM_TARGET,
            decoded,
            suppressed = decoded - tail.len(),
            replaced = state.assembler.live_word_count(),
            agreed,
            live = tail.len(),
            "stream decode window"
        );

        #[cfg(feature = "diarization-runtime")]
        if let Some(dia) = state.diarization_state.as_mut()
            && let Some(speaker) = diarization::last_turn_speaker(dia)
        {
            for w in &mut tail {
                w.speaker = Some(speaker);
            }
        }

        // A cancelled re-decode may cover less audio than the previous live
        // hypothesis. Keep that readable tail instead of replacing it by empty
        // or shorter text. The committed prefix is never modified here.
        if !state.abort_requested() || tail.len() > state.assembler.live_word_count() {
            state.assembler.set_words(tail);
        }
    }
}
