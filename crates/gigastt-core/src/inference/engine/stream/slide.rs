//! Preserve revisable words when advancing the encoder window.
use super::*;
impl Engine {
    pub(super) fn commit_and_slide(&self, state: &mut StreamingState) {
        let stable = self.stable_prefix_enabled(state);
        let live = state.assembler.live_word_count();
        let committed = if stable {
            Self::cap_commit_stable_prefix(state)
        } else {
            state.cap_streak = 0;
            state.assembler.commit_live();
            live
        };
        tracing::debug!(
            target: STREAM_TARGET,
            committed, live, agreed = state.agreed_prefix, streak = state.cap_streak,
            window_samples = state.audio_buffer.len(), stable,
            "stream window cap: committed prefix, sliding"
        );
        // Without a fresh anchor, sliding loses the uncommitted words at the
        // seam. Keep the buffer until consensus, except for an empty tail
        // (silence), which would otherwise grow the buffer unboundedly.
        if stable && committed > 0 {
            let first_live = state.assembler.live_words().first().map(|w| w.start);
            Self::slide_streaming_window_anchored(state, first_live);
        } else if !stable || state.assembler.live_word_count() == 0 {
            Self::slide_streaming_window(state);
        }
    }

    fn slide_by(state: &mut StreamingState, samples: usize, context: usize) {
        if samples > 0 {
            audio::consume_audio_buffer(&mut state.audio_buffer, samples);
            state.window_start_samples += samples;
        }
        state.context_samples = context;
    }

    /// Slide the streaming audio window, retaining left context for the next decode.
    pub(crate) fn slide_streaming_window(state: &mut StreamingState) {
        let keep = STREAM_LEFT_CONTEXT_SAMPLES.min(state.audio_buffer.len());
        let slide_off = state.audio_buffer.len() - keep;
        Self::slide_by(state, slide_off, keep);
    }

    /// Commit words shared by consecutive hypotheses before the right-edge
    /// horizon. At [`STREAM_CAP_STREAK_MAX`] agreement becomes optional, but
    /// the horizon still applies. Keep the audio if no live word can commit.
    pub(crate) fn cap_commit_stable_prefix(state: &mut StreamingState) -> usize {
        let live = state.assembler.live_words();
        let edge_s = (state.window_start_samples + state.audio_buffer.len()) as f64 / 16000.0;
        let horizon_s = edge_s - STREAM_COMMIT_HORIZON_SECS;
        // Beyond agreement, never commit a word ending within the horizon of
        // the buffer's right edge — it may be mid-word, decoded from incomplete
        // audio ("разва" instead of "развалины").
        let mut n = state.agreed_prefix.min(live.len());
        while n > 0 && live[n - 1].end > horizon_s {
            n -= 1;
        }
        if n == 0 && !live.is_empty() {
            state.cap_streak += 1;
            if state.cap_streak >= STREAM_CAP_STREAK_MAX {
                // Commit the pre-horizon prefix even without agreement.
                // Edge words keep waiting; revised timestamps may keep them
                // inside the horizon indefinitely.
                while n < live.len() && live[n].end <= horizon_s {
                    n += 1;
                }
                state.cap_streak = 0;
            }
        } else {
            state.cap_streak = 0;
        }
        state.assembler.commit_prefix(n)
    }

    /// Retain left context before the committed coverage end without truncating
    /// the first live word. Only slide after committing a new prefix: sliding
    /// otherwise would suppress the uncommitted tail on the next pass.
    pub(crate) fn slide_streaming_window_anchored(
        state: &mut StreamingState,
        first_live_start_s: Option<f64>,
    ) {
        let Some(end_s) = state.assembler.committed_coverage_end() else {
            return;
        };
        let boundary = (end_s * 16000.0).round() as usize;
        if boundary <= state.window_start_samples {
            return;
        }
        let mut new_start = boundary
            .saturating_sub(STREAM_LEFT_CONTEXT_SAMPLES)
            .max(state.window_start_samples);
        if let Some(start_s) = first_live_start_s {
            let first_live = (start_s * 16000.0).floor() as usize;
            new_start = new_start.min(first_live);
        }
        let slide_off = new_start - state.window_start_samples;
        Self::slide_by(state, slide_off, boundary - new_start);
    }
}
