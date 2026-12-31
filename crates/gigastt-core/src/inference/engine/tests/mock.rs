//! Stable test entry points for scripted recognition and streaming behavior.
use std::sync::Arc;

use crate::inference::{
    EndpointMode, EndpointReason, Engine, HotwordOverride, TranscribeOverrides, WordInfo,
};
use crate::runtime::mock::MockSession;
use crate::runtime::tensor::{Shape, Tensor, TensorData};
use fixtures::{
    blank_run_engine, decode_cap, decode_stride, number_segment, tiny_mock_engine,
    tiny_mock_engine_variant,
};

mod fixtures;
mod precision_greedy;
mod requests;
mod retention;

const ENC_DIM: usize = 768;

#[test]
fn test_engine_loads_with_mock_runtime() {
    let _ = tiny_mock_engine();
}

#[test]
fn test_engine_mock_runtime_decodes_silence() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let samples = vec![0.0f32; 100]; // < N_FFT → one padded mel frame
    let result = engine
        .transcribe_samples(&samples, &mut guard)
        .expect("mock decode must not error");

    assert!(result.text.is_empty(), "blank-only decode yields no text");
    assert!(result.words.is_empty());
    assert!((result.duration_s - 100.0 / 16000.0).abs() < 1e-9);
}

#[test]
fn test_validate_overrides_truth_table() {
    let (engine, _tmp) = tiny_mock_engine();
    requests::validate_flags_and_limits(&engine);
}

#[test]
fn test_request_hotword_biaser_semantics() {
    let (engine, _tmp) = tiny_mock_engine();
    let engine = engine.with_hotwords(&[("hi".into(), 1.0)], 5.0);
    assert!(engine.has_hotwords(), "boot biaser attached");
    let bias = |phrases, boost| engine.build_request_biaser(&HotwordOverride::new(phrases, boost));
    assert!(
        bias(vec![], None).is_none(),
        "empty override forces biasing off"
    );
    let built = bias(vec!["hi".into()], Some(7.0)).expect("representable phrase should compile");
    assert_eq!(built.phrase_count(), 1);
    assert!(bias(vec!["hi".into()], None).is_some());
    assert!(
        bias(vec!["яяяя".into()], None).is_none(),
        "unrepresentable phrases drop the temporary biaser"
    );
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides::default()),
        Ok(())
    );
    assert!(engine.has_hotwords());
}

#[test]
fn test_ctc_head_attaches_a_biaser() {
    use crate::model::ModelVariant;

    // The prefix beam can apply both boot and per-request glossaries.
    let (mut engine, _tmp) = tiny_mock_engine();
    engine.variant = ModelVariant::MlCtc;

    let engine = engine.with_hotwords(&[("hi".into(), 1.0)], 5.0);
    assert!(
        engine.has_hotwords(),
        "a CTC head biases through the prefix beam"
    );

    let per_request = HotwordOverride::new(vec!["hi".into()], Some(7.0));
    assert!(
        engine.build_request_biaser(&per_request).is_some(),
        "a per-request glossary applies on a CTC head too"
    );
}

#[test]
fn test_transcribe_samples_with_overrides_vad_off_matches_default() {
    // `?vad=false` on a VAD-less engine is a no-op relative to the default
    // path (both decode the whole buffer), so the output must be identical.
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let samples = vec![0.0f32; 100];
    let baseline = engine
        .transcribe_samples(&samples, &mut guard)
        .expect("baseline decode");
    let with_vad_off = engine
        .transcribe_request(
            super::TranscribeRequest::new(super::TranscribeSource::Samples(&samples))
                .with_overrides(TranscribeOverrides {
                    vad: Some(false),
                    ..Default::default()
                }),
            &mut guard,
        )
        .expect("vad-off decode");
    assert_eq!(baseline.text, with_vad_off.text);
    assert_eq!(baseline.words.len(), with_vad_off.words.len());
}

#[test]
fn test_diarization_requested_without_speaker_model_records_notice() {
    use crate::inference::{DiarizationOutcome, TranscribeRequest, TranscribeSource};
    use std::sync::OnceLock;

    // Always record a missing model, including in builds without diarization.
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let samples = vec![0.0f32; 100];
    let sink: Arc<OnceLock<DiarizationOutcome>> = Arc::new(OnceLock::new());
    let req = TranscribeRequest::new(TranscribeSource::Samples(&samples))
        .with_diarization(true)
        .with_diarization_outcome(Some(sink.clone()));
    engine
        .transcribe_request(req, &mut guard)
        .expect("decode should succeed");
    assert_eq!(
        sink.get().copied(),
        Some(DiarizationOutcome::NoSpeakerModel),
        "diarization requested without a model must be reported, not silent"
    );
}

#[test]
fn test_create_state_postprocess_overrides_default_to_none() {
    // A fresh streaming state inherits the engine boot policy: both
    // per-session overrides start unset.
    let (engine, _tmp) = tiny_mock_engine();
    let state = engine.create_state(false);
    assert_eq!(state.punctuation, None);
    assert_eq!(state.itn, None);
}

#[test]
fn test_flush_state_applies_itn_per_engine_default() {
    let seg = number_segment(Some(true), None);
    assert_eq!(seg.text, "21");
    // Word payloads stay raw even when the transcript is digitized.
    assert_eq!(seg.words[0].word, "двадцать");
    assert_eq!(seg.words[1].word, "один");
}

#[test]
fn test_flush_state_session_override_disables_itn() {
    assert_eq!(
        number_segment(Some(true), Some(false)).text,
        "двадцать один"
    );
}

#[test]
fn test_flush_state_default_leaves_text_raw() {
    assert_eq!(number_segment(None, None).text, "двадцать один");
}

#[test]
fn test_flush_state_punctuation_request_without_punctuator_is_noop() {
    // `Configure{punctuation:true}` on a punct-less server degrades
    // gracefully: the final is emitted unchanged (streaming never
    // errors on post-processing, unlike the REST 409).
    let (engine, _tmp) = tiny_mock_engine();
    let mut state = engine.create_state(false);
    state.punctuation = Some(true);
    state
        .assembler
        .set_words(vec![super::word("hello", 0.0, 0.4)]);
    let seg = engine.flush_state(&mut state).expect("flush");
    assert_eq!(seg.text, "hello");
}

#[test]
fn test_process_chunk_blank_endpoint_finalizes_without_vad() {
    let segment = decode_stride(None, false);
    assert!(segment.is_final);
    assert!(segment.speech_final);
    assert_eq!(segment.endpoint_reason, Some(EndpointReason::Blank));
    assert_eq!(segment.text, "hi");
}

#[test]
fn test_process_chunk_blank_endpoint_ignored_with_vad() {
    // VAD owns endpointing even when its configured silence exceeds the decoder threshold.
    let segment = decode_stride(None, true);
    assert!(!segment.is_final);
    assert!(!segment.speech_final);
    assert!(segment.endpoint_reason.is_none());
    assert_eq!(segment.text, "hi");
}

// 2.5 s of mel FFT plus the decode loop does not finish inside the
// nightly Miri budget. The cap behaviour still runs on every native test.
#[test]
#[cfg_attr(miri, ignore = "2.5 s of mel FFT does not finish under Miri")]
fn test_process_chunk_window_cap_emits_partial_not_final() {
    let (segment, state) = decode_cap(None);
    assert!(!segment.is_final, "window cap must not emit a command");
    assert!(!segment.speech_final);
    assert!(segment.endpoint_reason.is_none());
    assert_eq!(segment.text, "hi");
    assert!(
        !state.assembler.is_empty(),
        "stable prefix must remain after cap commit"
    );
}
#[test]
#[cfg_attr(miri, ignore = "2.5 s of mel FFT does not finish under Miri")]
fn test_process_chunk_configured_window_defers_cap() {
    let (segment, state) = decode_cap(Some(7.5));
    assert!(!segment.is_final);
    assert_eq!(segment.text, "hi");
    assert_eq!(
        state.context_samples, 0,
        "no slide may happen below the configured cap"
    );
    assert_eq!(state.window_start_samples, 0);
}

#[test]
fn test_process_chunk_assistant_mode_ignores_blank_without_vad() {
    let segment = decode_stride(Some(EndpointMode::Assistant), false);
    assert!(!segment.is_final);
    assert_eq!(segment.text, "hi");
}

#[test]
fn test_process_chunk_manual_mode_never_auto_finalizes() {
    let segment = decode_stride(Some(EndpointMode::Manual), false);
    assert!(!segment.is_final);
}

#[test]
fn test_flush_state_marks_stop_endpoint_reason() {
    let (engine, _tmp) = blank_run_engine(79);
    let mut state = engine.create_state(false);
    state
        .assembler
        .append(vec![WordInfo::new("bye", 0.0, 0.3, 0.9, None)]);
    let seg = engine.flush_state(&mut state).expect("flush");
    assert!(seg.is_final);
    assert!(seg.speech_final);
    assert_eq!(seg.endpoint_reason, Some(EndpointReason::Stop));
    assert_eq!(seg.text, "bye");
}

#[test]
fn test_stream_endpoint_duration_boot_default_and_session_isolation() {
    use crate::inference::EndpointSilence;
    let (engine, _tmp) = blank_run_engine(79);
    let engine = engine.with_endpoint_silence(EndpointSilence::new(1000).unwrap());
    let mut short = engine.create_state(false);
    let mut long = engine.create_state(false);
    assert_eq!(long.endpoint_silence.milliseconds(), 1000);
    short.endpoint_silence = EndpointSilence::new(600).unwrap();
    let chunk = vec![0.0f32; 12800];
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let segs = engine.process_chunk(&chunk, &mut long, &mut guard).unwrap();
    assert!(!segs[0].is_final);
    assert_eq!(short.endpoint_silence.milliseconds(), 600);
    assert_eq!(
        engine.create_state(false).endpoint_silence.milliseconds(),
        1000
    );

    use EndpointMode::{Assistant, Auto, Manual};
    assert!(!Engine::speech_endpoint(Auto, true, false, true));
    assert!(!Engine::speech_endpoint(Manual, true, true, false));
    assert!(!Engine::speech_endpoint(Assistant, true, false, false));
    assert!(Engine::speech_endpoint(Auto, false, true, true));
}

#[test]
fn test_blank_only_window_finishes_previously_committed_utterance() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let mut state = engine.create_state(false);
    state.endpoint_silence = crate::inference::EndpointSilence::new(40).unwrap();
    state
        .assembler
        .append(vec![retention::w("earlier", 0.0, 0.1)]);
    state.assembler.commit_live();
    // This mock emits one blank encoder frame and no tokens. The utterance
    // still exists even though its speech has left the retained decode window.
    state.pending_samples = 12800;
    let segments = engine
        .process_chunk(&vec![0.0; 320], &mut state, &mut guard)
        .unwrap();
    assert_eq!(segments.len(), 1);
    assert!(segments[0].is_final);
    assert_eq!(segments[0].text, "earlier");
    assert_eq!(segments[0].endpoint_reason, Some(EndpointReason::Blank));
}

#[test]
fn test_cap_commit_stable_prefix_commits_agreed_prefix_within_horizon() {
    retention::cap_commit_stable_prefix_commits_agreed_prefix_within_horizon();
}

#[test]
fn test_cap_commit_stable_prefix_horizon_blocks_edge_word() {
    retention::cap_commit_stable_prefix_horizon_blocks_edge_word();
}

#[test]
fn test_cap_commit_stable_prefix_streak_forces_prehorizon_commit() {
    retention::cap_commit_stable_prefix_streak_forces_prehorizon_commit();
}

#[test]
fn test_slide_anchored_keeps_left_context_and_boundary() {
    retention::slide_anchored_keeps_left_context_and_boundary();
}

#[test]
fn test_slide_anchored_snaps_to_first_live_word() {
    retention::slide_anchored_snaps_to_first_live_word();
}

#[test]
fn test_slide_anchored_no_anchor_is_noop() {
    retention::slide_anchored_no_anchor_is_noop();
}

#[test]
fn test_moving_edge_hypotheses_disprove_retained_audio_cap() {
    retention::moving_edge_hypotheses_disprove_retained_audio_cap();
}

#[test]
fn test_retention_fixed_timestamp_eventually_leaves_horizon() {
    retention::retention_fixed_timestamp_eventually_leaves_horizon();
}

#[test]
fn test_retention_drifting_agreed_word_remains_uncommittable() {
    retention::retention_drifting_agreed_word_remains_uncommittable();
}

#[test]
fn test_retention_silence_slides_to_left_context() {
    retention::retention_silence_slides_to_left_context();
}

#[test]
fn test_predecoded_source_budget_rejects_before_inference() {
    requests::predecoded_source_budget_rejects_before_inference();
}

#[test]
fn test_predecoded_source_budget_accepts_exact_limit_and_default_conventions() {
    requests::predecoded_source_budget_accepts_exact_limit_and_default_conventions();
}

#[test]
fn test_predecoded_source_budget_preserves_controls_on_rejection() {
    requests::predecoded_source_budget_preserves_controls_on_rejection();
}

#[test]
#[cfg(feature = "file-decode")]
fn test_source_budget_encoded_and_predecoded_boundaries_match() {
    requests::source_budget_encoded_and_predecoded_boundaries_match();
}
