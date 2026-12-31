use super::*;
mod fixtures;
use fixtures::{FakeBackend, ab_script, blank_leading_logits, example_frame};

#[test]
fn test_abort_between_tokens_keeps_decoded_prefix() {
    let mut backend = FakeBackend::new(vec![0; 100], 2, 1);
    let result = backend.abort_after(2, 3);
    assert_eq!(result.tokens.len(), 3);
    assert_eq!(backend.joiner_calls, 3);
    assert!(result.tokens.iter().all(|t| t.frame_index == 0));
    assert!(!result.endpoint_detected);
}

#[test]
fn test_abort_during_blank_run_stops_cached_decode() {
    let mut backend = FakeBackend::new(vec![], 2, 1);
    let result = backend.abort_after(50, 3);
    assert!(result.tokens.is_empty());
    assert_eq!(backend.joiner_calls, 3);
    assert_eq!(backend.decoder_calls, 1);
}

#[test]
fn test_extract_encoder_frame_first() {
    assert_eq!(example_frame(0), vec![1.0, 4.0]);
}

#[test]
fn test_extract_encoder_frame_last() {
    assert_eq!(example_frame(2), vec![3.0, 6.0]);
}

#[test]
fn test_extract_encoder_frame_middle() {
    assert_eq!(example_frame(1), vec![2.0, 5.0]);
}

#[test]
fn test_argmax_clear_winner() {
    let logits = vec![0.1, 0.5, 0.9, 0.2];
    assert_eq!(argmax(&logits, 999), 2);
}

#[test]
fn test_argmax_tie_returns_last() {
    let logits = vec![1.0, 1.0, 0.5];
    assert_eq!(argmax(&logits, 999), 1);
}

#[test]
fn test_argmax_single_element() {
    let logits = vec![42.0];
    assert_eq!(argmax(&logits, 999), 0);
}

#[test]
fn test_argmax_negative_values() {
    let logits = vec![-3.0, -1.0, -2.0];
    assert_eq!(argmax(&logits, 999), 1);
}

#[test]
fn test_argmax_empty_returns_blank() {
    let logits: Vec<f32> = vec![];
    assert_eq!(argmax(&logits, 1024), 1024);
}

#[test]
fn test_argmax_blank_id_selected() {
    let logits = vec![0.1, 0.2, 0.9]; // index 2 is max
    assert_eq!(argmax(&logits, 2), 2); // blank_id matches argmax
}

#[test]
fn test_biasing_emits_at_most_one_token_per_frame() {
    // A boost that repeatedly defeats blank on the same frame would stutter.
    let biaser = Biaser::from_sequences(vec![vec![1, 2]], 5.0).expect("biaser compiles");
    let mut backend = FakeBackend::flat(blank_leading_logits(), 4);
    let result = backend.decode(3, &mut DecoderState::new(4), Some(&biaser));
    let frames: Vec<usize> = result.tokens.iter().map(|t| t.frame_index).collect();
    assert_eq!(
        frames,
        vec![0, 1, 2],
        "each frame may contribute one biased token, not a burst"
    );
    let ids: Vec<usize> = result.tokens.iter().map(|t| t.token_id).collect();
    assert_eq!(&ids[..2], &[1, 2], "hotword advances across frames");
}

#[test]
fn test_biasing_reports_the_models_own_confidence() {
    let logits = blank_leading_logits();
    let biaser = Biaser::from_sequences(vec![vec![1, 2]], 5.0).expect("biaser compiles");
    let mut backend = FakeBackend::flat(logits.clone(), 4);
    let result = backend.decode(1, &mut DecoderState::new(4), Some(&biaser));
    assert_eq!(result.tokens.len(), 1);
    let expected = token_confidence(&logits, 1);
    assert!(
        (result.tokens[0].confidence - expected).abs() < 1e-6,
        "confidence {} should be the un-boosted {expected}",
        result.tokens[0].confidence
    );
}

#[test]
fn test_biasing_leaves_a_confident_model_pick_alone() {
    let mut logits = vec![0.0; 5];
    logits[3] = 10.0; // a non-hotword token the model is sure about
    logits[1] = 1.0;
    let biaser = Biaser::from_sequences(vec![vec![1, 2]], 5.0).expect("biaser compiles");
    let mut backend = FakeBackend::flat(logits, 4);
    let result = backend.decode(1, &mut DecoderState::new(4), Some(&biaser));
    assert_eq!(
        result.tokens.len(),
        MAX_TOKENS_PER_STEP,
        "an unbiased pick is not rationed by the biasing budget"
    );
    assert!(result.tokens.iter().all(|t| t.token_id == 3));
}

#[test]
fn test_greedy_decode_happy_path() {
    let mut backend = FakeBackend::new(vec![1, 4, 2, 4], 5, 4);
    let mut state = DecoderState::new(4);
    let result = backend.decode(2, &mut state, None);
    assert_eq!(result.tokens.len(), 2);
    assert_eq!(result.tokens[0].token_id, 1);
    assert_eq!(result.tokens[0].frame_index, 0);
    assert_eq!(result.tokens[1].token_id, 2);
    assert_eq!(result.tokens[1].frame_index, 1);
    assert_eq!(state.prev_token, 2);
    assert_eq!(state.h.len(), PRED_HIDDEN);
    assert!(!result.endpoint_detected);
}

#[test]
fn test_greedy_decode_blank_run_skips_decoder() {
    let mut backend = FakeBackend::new(vec![1, 4, 4, 4, 4], 5, 4);
    let result = backend.decode(4, &mut DecoderState::new(4), None);
    assert_eq!(result.tokens.len(), 1);
    assert_eq!(
        backend.decoder_calls, 2,
        "decoder must not run during the blank run"
    );
    assert!(backend.joiner_calls >= 5);
}

#[test]
fn test_greedy_decode_endpoint_after_threshold_blanks() {
    let mut script = vec![1usize];
    script.extend(std::iter::repeat_n(4usize, ENDPOINT_BLANK_THRESHOLD + 1));
    let frames = ENDPOINT_BLANK_THRESHOLD + 2;
    let mut backend = FakeBackend::new(script, 5, 4);
    let result = backend.decode(frames, &mut DecoderState::new(4), None);
    assert!(
        result.endpoint_detected,
        "{ENDPOINT_BLANK_THRESHOLD}+ blanks after a token must endpoint"
    );
}

#[test]
fn test_greedy_decode_no_endpoint_before_first_token() {
    let frames = ENDPOINT_BLANK_THRESHOLD + 5;
    let mut backend = FakeBackend::new(vec![4usize; frames], 5, 4);
    let result = backend.decode(frames, &mut DecoderState::new(4), None);
    assert!(result.tokens.is_empty());
    assert!(
        !result.endpoint_detected,
        "blanks before any token must not endpoint"
    );
}

#[test]
fn test_greedy_decode_token_cap_does_not_inflate_blanks() {
    let mut backend = FakeBackend::new(vec![1usize; MAX_TOKENS_PER_STEP + 1], 5, 4);
    let mut state = DecoderState::new(4);
    let result = backend.decode(1, &mut state, None);
    assert_eq!(result.tokens.len(), MAX_TOKENS_PER_STEP);
    assert_eq!(
        state.consecutive_blanks, 0,
        "token cap must not inflate the blank counter"
    );
    assert!(!result.endpoint_detected);
}

#[test]
fn test_argmax_with_confidence_clear_winner() {
    let (tok, conf) = argmax_with_confidence(&[0.1, 5.0, 0.2], 99);
    assert_eq!(tok, 1);
    assert!(
        conf > 0.5 && conf <= 1.0,
        "confidence should be a softmax prob in (0.5, 1], got {conf}"
    );
}

#[test]
fn test_argmax_with_confidence_empty_returns_blank_zero() {
    let (tok, conf) = argmax_with_confidence(&[], 1024);
    assert_eq!(tok, 1024);
    assert_eq!(conf, 0.0);
}

#[test]
fn test_bias_steers_argmax_to_boosted_token() {
    let mut backend = FakeBackend::scripted(ab_script(), 4, 3);
    let mut state = DecoderState::new(3);
    let unbiased = backend.decode(2, &mut state, None);
    assert_eq!(unbiased.tokens.len(), 1);
    assert_eq!(unbiased.tokens[0].token_id, 1, "no bias → model picks A");
    let biaser = Biaser::from_sequences(vec![vec![2]], 5.0).unwrap();
    let mut backend = FakeBackend::scripted(ab_script(), 4, 3);
    let mut state = DecoderState::new(3);
    let biased = backend.decode(2, &mut state, Some(&biaser));
    assert_eq!(biased.tokens.len(), 1);
    assert_eq!(
        biased.tokens[0].token_id, 2,
        "boost must steer the argmax from A to the hotword token B"
    );
}

#[test]
fn test_bias_prefix_advances_then_boosts_continuation() {
    // The first label starts the prefix. Token 2 can beat 1 only on the next frame.
    // High blank logits between frames prevent additional emissions.
    let script = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
        vec![0.0, 0.0, 0.0, 100.0, 0.0, 0.0],
        vec![0.0, 2.0, 1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 100.0, 0.0, 0.0],
    ];
    let biaser = Biaser::from_sequences(vec![vec![5, 2]], 5.0).unwrap();
    let mut backend = FakeBackend::scripted(script, 6, 3);
    let result = backend.decode(2, &mut DecoderState::new(3), Some(&biaser));
    assert_eq!(
        result.tokens.iter().map(|t| t.token_id).collect::<Vec<_>>(),
        vec![5, 2],
        "prefix [5] must advance so the boost on the continuation 2 steers frame 1"
    );
}

#[test]
fn test_bias_none_is_byte_for_byte_unchanged() {
    // Token 0 stays below both labels even with its boost, exercising the no-op path.
    let base_script = || {
        vec![
            vec![0.0, 2.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 100.0],
            vec![0.0, 1.5, 2.5, 0.0],
            vec![0.0, 0.0, 0.0, 100.0],
        ]
    };
    let mut b_none = FakeBackend::scripted(base_script(), 4, 3);
    let mut s_none = DecoderState::new(3);
    let none = b_none.decode(2, &mut s_none, None);
    let biaser = Biaser::from_sequences(vec![vec![0]], 0.5).unwrap();
    let mut b_some = FakeBackend::scripted(base_script(), 4, 3);
    let mut s_some = DecoderState::new(3);
    let some = b_some.decode(2, &mut s_some, Some(&biaser));
    assert_eq!(
        none.tokens.iter().map(|t| t.token_id).collect::<Vec<_>>(),
        some.tokens.iter().map(|t| t.token_id).collect::<Vec<_>>(),
        "a non-winning hotword must not change the decoded tokens"
    );
    assert_eq!(none.tokens.len(), 2);
}

#[test]
fn test_blank_frames_skip_confidence_normalization() {
    let mut backend = FakeBackend::new(vec![], 3, 2);
    CONFIDENCE_NORMALIZATIONS.with(|count| count.set(0));
    let result = backend.decode(20, &mut DecoderState::new(2), None);
    assert!(result.tokens.is_empty());
    assert_eq!(backend.joiner_calls, 20);
    assert_eq!(CONFIDENCE_NORMALIZATIONS.with(|count| count.get()), 0);
}

#[test]
fn test_capped_tied_tokens_normalize_only_emissions() {
    let logits = vec![0.0, 1.0, 1.0];
    let expected = token_confidence(&logits, 2).to_bits();
    let mut backend = FakeBackend::flat(logits, 0);
    CONFIDENCE_NORMALIZATIONS.with(|count| count.set(0));
    let result = backend.decode(1, &mut DecoderState::new(0), None);
    assert_eq!(result.tokens.len(), MAX_TOKENS_PER_STEP);
    assert!(
        result
            .tokens
            .iter()
            .all(|t| t.token_id == 2 && t.confidence.to_bits() == expected)
    );
    assert_eq!(
        CONFIDENCE_NORMALIZATIONS.with(|count| count.get()),
        MAX_TOKENS_PER_STEP
    );
}

#[test]
fn test_endpoint_clears_when_speech_resumes_in_window() {
    let mut script = vec![0];
    script.extend(std::iter::repeat_n(4, ENDPOINT_BLANK_THRESHOLD));
    script.extend([1, 4]);
    let frames = ENDPOINT_BLANK_THRESHOLD + 1;
    let mut backend = FakeBackend::new(script, 5, 4);
    let result = backend.decode(frames, &mut DecoderState::new(4), None);
    assert_eq!(result.tokens.len(), 2);
    assert!(
        !result.endpoint_detected,
        "an internal pause must not finalize resumed speech"
    );
}

#[test]
fn test_endpoint_configured_threshold_does_not_change_tokens() {
    let mut outputs = Vec::new();
    for (threshold, expected) in [
        (14, true),
        (15, true),
        (16, false),
        (25, false),
        (38, false),
    ] {
        let mut script = vec![0];
        script.extend(std::iter::repeat_n(4, 15));
        let mut backend = FakeBackend::new(script, 5, 4);
        let mut state = DecoderState::new(4);
        state.endpoint_blank_threshold = threshold;
        let result = backend.decode(15, &mut state, None);
        assert_eq!(result.endpoint_detected, expected);
        outputs.push(
            result
                .tokens
                .iter()
                .map(|t| (t.token_id, t.frame_index))
                .collect::<Vec<_>>(),
        );
    }
    assert!(outputs.windows(2).all(|w| w[0] == w[1]));
}
