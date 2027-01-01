//! Stable-prefix commitment, anchored slides and retention without model calls.
use super::*;
use crate::inference::StreamingState;
use crate::inference::windows::{
    STREAM_DECODE_STRIDE_SAMPLES, STREAM_LEFT_CONTEXT_SAMPLES, STREAM_MAX_WINDOW_SAMPLES,
};
fn bare_state(
    words: Vec<WordInfo>,
    window_start: usize,
    buf_len: usize,
    ctx: usize,
) -> StreamingState {
    StreamingState {
        commit_policy: crate::inference::CommitPolicy::Auto,
        abort: None,
        partial: None,
        failed: false,
        decoder: crate::inference::DecoderState::new(1),
        audio_buffer: vec![0.0; buf_len],
        assembler: {
            let mut a = crate::inference::TranscriptAssembler::new();
            a.set_words(words);
            a
        },
        window_start_samples: window_start,
        context_samples: ctx,
        pending_samples: 0,
        resampler: None,
        mel_fft_input: Vec::new(),
        mel_power: Vec::new(),
        mel_output: Vec::new(),
        resample_output_buf: Vec::new(),
        vad_endpointer: None,
        punctuation: None,
        itn: None,
        endpoint_mode: EndpointMode::Auto,
        endpoint_silence: crate::inference::EndpointSilence::default(),
        agreed_prefix: 0,
        cap_streak: 0,
        #[cfg(feature = "diarization-runtime")]
        diarization_state: None,
    }
}

pub(super) fn w(word: &str, start: f64, end: f64) -> WordInfo {
    WordInfo::new(word, start, end, 0.9, None)
}

fn add_stride(state: &mut StreamingState) {
    state
        .audio_buffer
        .resize(state.audio_buffer.len() + STREAM_DECODE_STRIDE_SAMPLES, 0.);
}

pub(super) fn cap_commit_stable_prefix_commits_agreed_prefix_within_horizon() {
    // 3 live words, hypotheses agree on the first 2; edge at 2.5 s, horizon
    // 1.0 s → words ending by 1.5 s are committable.
    let mut st = bare_state(
        vec![w("a", 0.0, 0.5), w("b", 0.5, 1.0), w("c", 1.4, 1.7)],
        0,
        16000 * 5 / 2,
        0,
    );
    st.agreed_prefix = 2;
    let n = Engine::cap_commit_stable_prefix(&mut st);
    assert_eq!(n, 2);
    assert_eq!(st.assembler.committed_coverage_end(), Some(1.0));
    assert_eq!(st.assembler.live_word_count(), 1);
    assert_eq!(st.cap_streak, 0);
}

pub(super) fn cap_commit_stable_prefix_horizon_blocks_edge_word() {
    // Full agreement, but the last word ends at 2.0 s — inside the 1.0 s
    // horizon of the 2.5 s edge — so only the first word commits.
    let mut st = bare_state(
        vec![w("a", 0.0, 0.5), w("b", 1.6, 2.0)],
        0,
        16000 * 5 / 2,
        0,
    );
    st.agreed_prefix = 2;
    let n = Engine::cap_commit_stable_prefix(&mut st);
    assert_eq!(n, 1, "edge word inside the commit horizon must wait");
    assert_eq!(st.assembler.live_word_count(), 1);
}

pub(super) fn cap_commit_stable_prefix_streak_forces_prehorizon_commit() {
    // No agreement three times in a row: the third hit force-commits the
    // pre-horizon prefix to bound the buffer (horizon still respected).
    let mut st = bare_state(
        vec![w("a", 0.0, 0.5), w("b", 1.6, 2.0)],
        0,
        16000 * 5 / 2,
        0,
    );
    st.agreed_prefix = 0;
    assert_eq!(Engine::cap_commit_stable_prefix(&mut st), 0);
    assert_eq!(st.cap_streak, 1);
    assert_eq!(Engine::cap_commit_stable_prefix(&mut st), 0);
    assert_eq!(st.cap_streak, 2);
    assert_eq!(
        Engine::cap_commit_stable_prefix(&mut st),
        1,
        "third disagreement commits the pre-horizon prefix"
    );
    assert_eq!(st.cap_streak, 0);
    assert_eq!(st.assembler.committed_coverage_end(), Some(0.5));
}

pub(super) fn slide_anchored_keeps_left_context_and_boundary() {
    // Committed coverage ends at 2.0 s in a 4 s window starting at 0:
    // retained start = 0.5 s, suppression boundary at 2.0 s (1.5 s context).
    let mut st = bare_state(vec![], 0, 16000 * 4, 0);
    st.assembler
        .set_words(vec![w("a", 1.0, 1.5), w("b", 1.5, 2.0)]);
    st.assembler.commit_prefix(2);
    Engine::slide_streaming_window_anchored(&mut st, None);
    assert_eq!(st.window_start_samples, 8000);
    assert_eq!(st.audio_buffer.len(), 16000 * 4 - 8000);
    assert_eq!(st.context_samples, 24000);
}

pub(super) fn slide_anchored_snaps_to_first_live_word() {
    // Committed coverage ends at 4.0 s, but the first still-live word is a
    // long straddler starting at 2.0 s (before the 4.0 − 1.5 s = 2.5 s
    // anchor): the window must start at the word start, not mid-word.
    let mut st = bare_state(vec![w("c", 2.0, 4.2)], 16000, 16000 * 3, 16000);
    st.assembler.set_words(vec![]);
    st.assembler
        .set_words(vec![w("a", 3.0, 3.5), w("b", 3.5, 4.0), w("c", 2.0, 4.2)]);
    st.assembler.commit_prefix(2);
    st.assembler.set_words(vec![w("c", 2.0, 4.2)]);
    Engine::slide_streaming_window_anchored(&mut st, Some(2.0));
    // boundary = 4.0 s → 64000; anchor would be 64000 − 24000 = 40000, but
    // the straddler starts at 2.0 s (32000) → snap to 32000.
    assert_eq!(st.window_start_samples, 32000);
    assert_eq!(st.context_samples, 64000 - 32000);
}

pub(super) fn slide_anchored_no_anchor_is_noop() {
    let mut st = bare_state(vec![w("a", 0.0, 0.5)], 0, 16000 * 3, 0);
    Engine::slide_streaming_window_anchored(&mut st, None);
    assert_eq!(st.window_start_samples, 0);
    assert_eq!(st.audio_buffer.len(), 16000 * 3);
    assert_eq!(st.context_samples, 0);
}

pub(super) fn moving_edge_hypotheses_disprove_retained_audio_cap() {
    let mut state = bare_state(vec![], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    state.endpoint_mode = EndpointMode::Manual;
    for step in 0..120 {
        add_stride(&mut state);
        let edge = state.audio_buffer.len() as f64 / 16000.0;
        state.assembler.set_words(vec![w(
            if step % 2 == 0 { "a" } else { "b" },
            edge - 0.3,
            edge - 0.1,
        )]);
        state.agreed_prefix = 0;
        let committed = Engine::cap_commit_stable_prefix(&mut state);
        assert_eq!(committed, 0);
        assert!(!Engine::speech_endpoint(
            state.endpoint_mode,
            true,
            true,
            true
        ));
        assert_eq!(state.window_start_samples, 0);
    }
    // A constructive counterexample: every word remains inside the moving
    // horizon, so even the streak fallback has nothing it may commit.
    assert_eq!(
        state.audio_buffer.len(),
        STREAM_MAX_WINDOW_SAMPLES + 120 * STREAM_DECODE_STRIDE_SAMPLES
    );
    assert_eq!(state.assembler.live_word_count(), 1);
    assert_eq!(state.assembler.committed_coverage_end(), None);
}

pub(super) fn retention_fixed_timestamp_eventually_leaves_horizon() {
    let mut state = bare_state(vec![w("word", 2.0, 2.4)], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    for _ in 0..3 {
        add_stride(&mut state);
        state.agreed_prefix = 0;
        if Engine::cap_commit_stable_prefix(&mut state) > 0 {
            Engine::slide_streaming_window_anchored(&mut state, None);
        }
    }
    assert_eq!(state.assembler.committed_coverage_end(), Some(2.4));
    assert!(state.window_start_samples > 0);
}

pub(super) fn retention_drifting_agreed_word_remains_uncommittable() {
    let mut state = bare_state(vec![], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    for _ in 0..60 {
        add_stride(&mut state);
        let edge = state.audio_buffer.len() as f64 / 16000.0;
        state.assembler.set_words(vec![w("same", 0.0, edge - 0.1)]);
        state.agreed_prefix = 1;
        assert_eq!(Engine::cap_commit_stable_prefix(&mut state), 0);
    }
    assert_eq!(
        state.audio_buffer.len(),
        STREAM_MAX_WINDOW_SAMPLES + 60 * STREAM_DECODE_STRIDE_SAMPLES
    );
}

pub(super) fn retention_silence_slides_to_left_context() {
    let mut state = bare_state(vec![], 0, 0, 0);
    state.endpoint_mode = EndpointMode::Manual;
    for _ in 0..120 {
        add_stride(&mut state);
        if state.audio_buffer.len() >= STREAM_MAX_WINDOW_SAMPLES {
            assert_eq!(Engine::cap_commit_stable_prefix(&mut state), 0);
            assert_eq!(state.assembler.live_word_count(), 0);
            Engine::slide_streaming_window(&mut state);
            assert_eq!(state.audio_buffer.len(), STREAM_LEFT_CONTEXT_SAMPLES);
        }
        assert!(state.audio_buffer.len() < STREAM_MAX_WINDOW_SAMPLES);
    }
    assert!(state.window_start_samples > STREAM_MAX_WINDOW_SAMPLES);
}
