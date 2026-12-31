//! Finalization, partial publication and commit policy.
use super::*;
impl Engine {
    /// Decode pending audio and finalize, preserving the historical return type.
    /// On failure, returns only a non-final readable partial (if any) and marks
    /// the state failed. Use [`Self::try_finish_stream`] to receive the error.
    pub fn finish_stream(
        &self,
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
    ) -> Option<TranscriptSegment> {
        match self.try_finish_stream(state, triplet) {
            Ok(segment) => segment,
            Err(error) => {
                tracing::warn!(target: STREAM_TARGET, "finish_stream failed: {error:#}");
                self.flush_state(state)
            }
        }
    }

    /// Decode sub-stride tail audio and return a successful final, or an error.
    /// Failed/cancelled states cannot resume decoding; their existing text stays
    /// available through `state.partial` and [`Self::flush_state`] as a partial.
    /// Successful flushes remain reusable and do not decode the same tail twice.
    ///
    /// Runtime panics mark the state failed and preserve its partial before
    /// resuming the unwind, so transport/binding boundaries can report a panic.
    pub fn try_finish_stream(
        &self,
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
    ) -> Result<Option<TranscriptSegment>, GigasttError> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.finish_pending(state, triplet)
        }));
        match outcome {
            Ok(result) => result.inspect_err(|_| self.fail_stream(state)),
            Err(panic) => {
                self.fail_stream(state);
                std::panic::resume_unwind(panic)
            }
        }
    }

    fn finish_pending(
        &self,
        state: &mut StreamingState,
        triplet: &mut SessionTriplet,
    ) -> Result<Option<TranscriptSegment>, GigasttError> {
        if state.abort_requested() {
            return Err(GigasttError::Cancelled);
        }
        let idle_slide = if state.pending_samples > 0 && state.audio_buffer.len() >= N_FFT {
            self.decode_window_inner(state, triplet, false)
                .map_err(|e| GigasttError::Inference { source: e.into() })?
                .vetoed
        } else {
            self.speech_admission_attached()
                && state.assembler.is_empty()
                && state.pending_samples == 0
        };
        if state.abort_requested() {
            return Err(GigasttError::Cancelled);
        }
        let segment = self.flush_state(state);
        // Postprocess cancellation sets failed. A later abort belongs to
        // the next call; polling again here could lose a completed final.
        if state.failed {
            return Err(GigasttError::Cancelled);
        }
        // A sub-frame tail cannot be decoded yet. Keep it pending so a
        // reusable flush can combine it with the next chunk.
        if state.audio_buffer.len() >= N_FFT {
            state.pending_samples = 0;
            if idle_slide {
                Self::slide_uncommitted_speech_window(state);
            } else {
                Self::slide_streaming_window(state);
            }
        }
        Ok(segment)
    }

    /// Flush accumulated text as a Final segment (called on Stop/Close).
    pub fn flush_state(&self, state: &mut StreamingState) -> Option<TranscriptSegment> {
        if state.abort_requested() {
            self.fail_stream(state);
            return (!state.assembler.is_empty())
                .then(|| self.stream_partial(state, now_timestamp()));
        }
        if state.assembler.is_empty() {
            return None;
        }
        match self.finalize_stream_segment(state, now_timestamp(), EndpointReason::Stop) {
            Ok(segment) => Some(segment),
            Err(_) => {
                self.fail_stream(state);
                Some(self.stream_partial(state, now_timestamp()))
            }
        }
    }

    /// Flush for a terminal cap (session limit or shutdown).
    ///
    /// Unlike [`Self::flush_state`], this always returns a final. Recognized
    /// text stays in `committed`; an empty assembler is an explicit truncated
    /// final, not a missing message.
    pub fn flush_truncated(&self, state: &mut StreamingState) -> TranscriptSegment {
        match self.flush_state(state) {
            Some(segment) => segment.into_truncated_final(),
            None => TranscriptSegment::empty_truncated_final(),
        }
    }

    fn stream_postprocess(&self, state: &StreamingState) -> Postprocess {
        Postprocess {
            itn: state.itn.unwrap_or(self.itn),
            punctuation: state.punctuation.unwrap_or(true),
        }
    }

    fn resolved_commit_policy(&self, state: &StreamingState) -> CommitPolicy {
        let options = self.stream_postprocess(state);
        match state.commit_policy {
            CommitPolicy::Auto if options.itn || (options.punctuation && self.has_punctuator()) => {
                CommitPolicy::OnFinalize
            }
            CommitPolicy::Auto => CommitPolicy::StablePrefix,
            policy => policy,
        }
    }

    /// Window slides still retain an internal prefix under ON_FINALIZE; only
    /// its public commitment is deferred, keeping the encoder buffer bounded.
    pub(in crate::inference::engine) fn stream_partial(
        &self,
        state: &StreamingState,
        timestamp: f64,
    ) -> TranscriptSegment {
        let mut segment = state.assembler.partial(timestamp);
        if self.resolved_commit_policy(state) == CommitPolicy::OnFinalize {
            segment.committed.clear();
            segment.tentative = segment.text.clone();
        }
        segment
    }

    /// Commit the remaining tail at a true endpoint. Post-processing may only
    /// rewrite tentative bytes; AUTO defers the entire utterance when ITN or
    /// punctuation is enabled, preserving the historical final text exactly.
    pub(super) fn finalize_stream_segment(
        &self,
        state: &mut StreamingState,
        timestamp: f64,
        reason: EndpointReason,
    ) -> Result<TranscriptSegment, GigasttError> {
        let partial = self.stream_partial(state, timestamp);
        #[cfg(test)]
        super::super::live_probe::begin_stage();
        #[cfg(test)]
        let postprocess_start = std::time::Instant::now();
        let tail = self.apply_text_postprocess(
            partial.tentative.trim_start().to_owned(),
            self.stream_postprocess(state),
            DecodeControls {
                abort: Some(&stream_abort(state)),
                ..Default::default()
            },
        )?;
        #[cfg(test)]
        super::super::live_probe::stage("postprocess", postprocess_start.elapsed());
        // Preserve the readable assembler if post-processing panics.
        let mut segment = state.assembler.finalize_with_reason(timestamp, reason);
        segment.text = match (partial.committed.is_empty(), tail.is_empty()) {
            (true, _) => tail,
            (_, true) => partial.committed,
            _ => format!("{} {}", partial.committed, tail),
        };
        segment.committed = segment.text.clone();
        segment.tentative.clear();
        if let Some(snapshot) = &state.partial {
            snapshot.clear();
        }
        Ok(segment)
    }
}
