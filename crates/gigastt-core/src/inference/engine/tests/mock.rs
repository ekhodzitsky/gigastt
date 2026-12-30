use std::collections::HashMap;
use std::sync::Arc;

use crate::inference::{EndpointMode, EndpointReason, Engine, PRED_HIDDEN, WordInfo};
use crate::runtime::mock::{MockFactory, MockSession};
use crate::runtime::tensor::{Shape, Tensor, TensorData};

const ENC_DIM: usize = 768;

fn tiny_mock_engine() -> (Engine, tempfile::TempDir) {
    tiny_mock_engine_variant(crate::model::ModelVariant::Rnnt)
}

fn tiny_mock_engine_variant(variant: crate::model::ModelVariant) -> (Engine, tempfile::TempDir) {
    let prefix = if variant == crate::model::ModelVariant::E2eRnnt {
        "v3_e2e_rnnt"
    } else {
        "v3_rnnt"
    };
    let vocab_file = if variant == crate::model::ModelVariant::E2eRnnt {
        "v3_e2e_rnnt_vocab.txt"
    } else {
        "v3_vocab.txt"
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    // Empty model files are enough for variant detection; the mock
    // runtime intercepts all session loading before the filesystem is
    // read for ONNX data. Builtin packs use INT8 (the stem keys the mock).
    std::fs::write(dir.join(format!("{prefix}_encoder_int8.onnx")), b"").unwrap();
    std::fs::write(dir.join(format!("{prefix}_decoder.onnx")), b"").unwrap();
    std::fs::write(dir.join(format!("{prefix}_joint.onnx")), b"").unwrap();
    // vocab: index 0 = "▁hi", index 1 = "<blk>" (blank wins on ties).
    std::fs::write(dir.join(vocab_file), "\u{2581}hi\n<blk>\n").unwrap();

    let mut sessions: HashMap<String, Arc<MockSession>> = HashMap::new();
    sessions.insert(
        format!("{prefix}_encoder_int8"),
        Arc::new(MockSession::new(
            vec![Shape::new(vec![1, 64, 1]), Shape::new(vec![1])],
            vec![
                Tensor::new(
                    Shape::new(vec![1, ENC_DIM, 1]),
                    TensorData::F32(vec![0.0; ENC_DIM]),
                )
                .unwrap(),
                Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![1])).unwrap(),
            ],
        )),
    );
    sessions.insert(
        format!("{prefix}_decoder"),
        Arc::new(MockSession::new(
            vec![
                Shape::new(vec![1, 1]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
            ],
            vec![
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
            ],
        )),
    );
    sessions.insert(
        format!("{prefix}_joint"),
        Arc::new(MockSession::new(
            vec![
                Shape::new(vec![1, ENC_DIM, 1]),
                Shape::new(vec![1, PRED_HIDDEN, 1]),
            ],
            vec![Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![0.0; 2])).unwrap()],
        )),
    );

    let factory = Box::new(MockFactory::new(sessions));
    let engine = crate::test_support::load_rnnt_engine_with_factory(dir, 1, factory)
        .expect("engine should load with mock runtime");
    (engine, tmp)
}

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
    use crate::inference::{
        HotwordOverride, MAX_HOTWORD_PHRASE_CHARS, MAX_HOTWORDS_PER_REQUEST, OverrideError,
        TranscribeOverrides,
    };

    // The tiny mock engine loads with no VAD and no punctuator attached,
    // so any knob turned *on* per-request must be rejected, and any knob
    // turned *off* (or ITN in either direction) must be accepted.
    let (engine, _tmp) = tiny_mock_engine();
    assert!(!engine.has_vad(), "mock engine has no VAD");
    assert!(!engine.has_punctuator(), "mock engine has no punctuator");

    // All absent → OK (byte-unchanged default path).
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides::default()),
        Ok(())
    );

    // vad=Some(true) with no VAD → err vad_not_loaded.
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            vad: Some(true),
            ..Default::default()
        }),
        Err(OverrideError::VadNotLoaded)
    );
    // vad=Some(false) is always OK (opting out never needs a resource).
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            vad: Some(false),
            ..Default::default()
        }),
        Ok(())
    );

    // punctuation=Some(true) with no punctuator → err.
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            punctuation: Some(true),
            ..Default::default()
        }),
        Err(OverrideError::PunctuationNotAvailable)
    );
    // punctuation=Some(false) is always OK.
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            punctuation: Some(false),
            ..Default::default()
        }),
        Ok(())
    );

    // itn=Some(true) is always OK (pure code, no model to load).
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            itn: Some(true),
            ..Default::default()
        }),
        Ok(())
    );
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides {
            itn: Some(false),
            ..Default::default()
        }),
        Ok(())
    );

    // Hotword DoS limits live on validate_hotwords (separate from
    // TranscribeOverrides so that type stays Copy/Eq).
    use crate::inference::HotwordError;
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(vec![], None)),
        Ok(())
    );
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(
            vec!["ok".into(), "fine".into()],
            Some(3.0),
        )),
        Ok(())
    );

    let at_cap: Vec<String> = (0..MAX_HOTWORDS_PER_REQUEST)
        .map(|i| format!("w{i}"))
        .collect();
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(at_cap, None)),
        Ok(())
    );
    let over_cap: Vec<String> = (0..=MAX_HOTWORDS_PER_REQUEST)
        .map(|i| format!("w{i}"))
        .collect();
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(over_cap, None)),
        Err(HotwordError::TooManyHotwords)
    );

    let ok_phrase: String = "а".repeat(MAX_HOTWORD_PHRASE_CHARS);
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(vec![ok_phrase], None)),
        Ok(())
    );
    let long_phrase: String = "а".repeat(MAX_HOTWORD_PHRASE_CHARS + 1);
    assert_eq!(
        engine.validate_hotwords(&HotwordOverride::new(vec![long_phrase], None)),
        Err(HotwordError::PhraseTooLong)
    );
}

#[test]
fn test_request_hotword_biaser_semantics() {
    use crate::inference::{HotwordOverride, TranscribeOverrides};

    // Pin the three-way hotword override contract without requiring a
    // real speech utterance:
    // - None → use engine boot biaser (build_request_biaser not used)
    // - Some(empty) → force off (build_request_biaser returns None)
    // - Some(phrases) → temporary Biaser when representable
    let (engine, _tmp) = tiny_mock_engine();
    // Mock vocab is "▁hi" + blank; "hi" encodes, unknown Cyrillic does not.
    let engine = engine.with_hotwords(&[("hi".into(), 1.0)], 5.0);
    assert!(engine.has_hotwords(), "boot biaser attached");

    // Force-off: empty phrase list yields no temporary biaser.
    let off = HotwordOverride::new(vec![], None);
    assert!(
        engine.build_request_biaser(&off).is_none(),
        "empty override forces biasing off"
    );

    // Representable phrase builds a temporary biaser.
    let on = HotwordOverride::new(vec!["hi".into()], Some(7.0));
    let built = engine
        .build_request_biaser(&on)
        .expect("representable phrase should compile");
    assert_eq!(built.phrase_count(), 1);

    // Default boost path (None) still builds when phrases are present.
    let default_boost = HotwordOverride::new(vec!["hi".into()], None);
    assert!(engine.build_request_biaser(&default_boost).is_some());

    // Unrepresentable-only phrases → None (decode continues without bias).
    let junk = HotwordOverride::new(vec!["яяяя".into()], None);
    assert!(
        engine.build_request_biaser(&junk).is_none(),
        "unrepresentable phrases drop the temporary biaser"
    );

    // hotwords=None is always valid and leaves the boot biaser in place
    // (has_hotwords stays true; decode path selects self.biaser).
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides::default()),
        Ok(())
    );
    assert!(engine.has_hotwords());
}

#[test]
fn test_ctc_head_attaches_a_biaser() {
    use crate::inference::HotwordOverride;
    use crate::model::ModelVariant;

    // A glossary used to be inert here: greedy CTC has no continuation
    // state, so the biaser was refused outright to stop the engine
    // claiming otherwise. The prefix beam gives it somewhere to act, so
    // both the boot biaser and the per-request one attach again.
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
    use crate::inference::TranscribeOverrides;

    // `?vad=false` on a VAD-less engine is a no-op relative to the default
    // path (both decode the whole buffer), so the output must be identical.
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let samples = vec![0.0f32; 100];
    let baseline = engine
        .transcribe_samples(&samples, &mut guard)
        .expect("baseline decode");
    let with_vad_off = engine
        .transcribe_samples_with_overrides(
            &samples,
            &mut guard,
            &TranscribeOverrides {
                vad: Some(false),
                ..Default::default()
            },
            None,
            false,
            None,
            super::super::DecodeControls::default(),
        )
        .expect("vad-off decode");
    assert_eq!(baseline.text, with_vad_off.text);
    assert_eq!(baseline.words.len(), with_vad_off.words.len());
}

#[test]
fn test_diarization_requested_without_speaker_model_records_notice() {
    use crate::inference::{DiarizationOutcome, TranscribeRequest, TranscribeSource};
    use std::sync::{Arc, OnceLock};

    // A `?diarization=true` request against an engine with no speaker
    // model must record `NoSpeakerModel` in the outcome sink so the
    // server can surface it, instead of silently returning an
    // all-empty-speaker transcript. Model-free: the tiny mock engine
    // never ships a WeSpeaker model, and a build without the
    // `diarization` feature reports the same outcome via the same sink.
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
    // Streaming finals go through the same ITN pass as the file path:
    // with the engine default on, number-words are digitized at flush.
    let (engine, _tmp) = tiny_mock_engine();
    let engine = engine.with_itn(true);
    let mut state = engine.create_state(false);
    state.assembler.set_words(vec![
        super::word("двадцать", 0.0, 0.4),
        super::word("один", 0.4, 0.8),
    ]);
    let seg = engine.flush_state(&mut state).expect("flush");
    assert_eq!(seg.text, "21");
    // Word payloads stay raw — only the joined text is rewritten.
    assert_eq!(seg.words[0].word, "двадцать");
    assert_eq!(seg.words[1].word, "один");
}

#[test]
fn test_flush_state_session_override_disables_itn() {
    // `Configure{itn:false}` wins over an ITN-on engine boot policy.
    let (engine, _tmp) = tiny_mock_engine();
    let engine = engine.with_itn(true);
    let mut state = engine.create_state(false);
    state.itn = Some(false);
    state.assembler.set_words(vec![
        super::word("двадцать", 0.0, 0.4),
        super::word("один", 0.4, 0.8),
    ]);
    let seg = engine.flush_state(&mut state).expect("flush");
    assert_eq!(seg.text, "двадцать один");
}

#[test]
fn test_flush_state_default_leaves_text_raw() {
    // Boot defaults (ITN off, no punctuator) reproduce the pre-feature
    // behaviour byte-for-byte.
    let (engine, _tmp) = tiny_mock_engine();
    let mut state = engine.create_state(false);
    state.assembler.set_words(vec![
        super::word("двадцать", 0.0, 0.4),
        super::word("один", 0.4, 0.8),
    ]);
    let seg = engine.flush_state(&mut state).expect("flush");
    assert_eq!(seg.text, "двадцать один");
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

/// Engine whose scripted joiner emits one "▁hi" token on its first call
/// and blanks afterwards, over a 16-frame encoder output: a single
/// decode then crosses the decoder's blank-run endpoint threshold
/// (15 consecutive blanks), reproducing a decoder endpoint without a
/// model. The encoder expects exactly one decode stride of audio
/// (12800 samples → 79 mel frames).
fn blank_run_engine() -> (Engine, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    std::fs::write(dir.join("v3_rnnt_encoder_int8.onnx"), b"").unwrap();
    std::fs::write(dir.join("v3_rnnt_decoder.onnx"), b"").unwrap();
    std::fs::write(dir.join("v3_rnnt_joint.onnx"), b"").unwrap();
    // vocab: index 0 = "▁hi", index 1 = "<blk>".
    std::fs::write(dir.join("v3_vocab.txt"), "\u{2581}hi\n<blk>\n").unwrap();

    // (12800 - N_FFT) / HOP_LENGTH + 1 mel frames for one stride.
    const MEL_FRAMES: usize = 79;
    // 16 frames: frame 0 emits the token, then a blank on the same
    // frame's second joiner call; frames 1..=15 add 15 more blanks —
    // 16 consecutive blanks, one above the endpoint threshold.
    const ENC_LEN: usize = 16;

    let mut sessions: HashMap<String, Arc<MockSession>> = HashMap::new();
    sessions.insert(
        "v3_rnnt_encoder_int8".into(),
        Arc::new(MockSession::new(
            vec![Shape::new(vec![1, 64, MEL_FRAMES]), Shape::new(vec![1])],
            vec![
                Tensor::new(
                    Shape::new(vec![1, ENC_DIM, ENC_LEN]),
                    TensorData::F32(vec![0.0; ENC_DIM * ENC_LEN]),
                )
                .unwrap(),
                Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![ENC_LEN as i64])).unwrap(),
            ],
        )),
    );
    sessions.insert(
        "v3_rnnt_decoder".into(),
        Arc::new(MockSession::new(
            vec![
                Shape::new(vec![1, 1]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
            ],
            vec![
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
            ],
        )),
    );
    sessions.insert(
        "v3_rnnt_joint".into(),
        Arc::new(
            MockSession::new(
                vec![
                    Shape::new(vec![1, ENC_DIM, 1]),
                    Shape::new(vec![1, PRED_HIDDEN, 1]),
                ],
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![0.0; 2])).unwrap(),
                ],
            )
            .with_script(vec![
                // First joiner call: token 0 ("▁hi") wins the argmax.
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![2.0, 0.0]))
                        .unwrap(),
                ],
                // All later calls: blank (id 1) wins.
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![0.0, 2.0]))
                        .unwrap(),
                ],
            ]),
        ),
    );

    let factory = Box::new(MockFactory::new(sessions));
    let engine = crate::test_support::load_rnnt_engine_with_factory(dir, 1, factory)
        .expect("engine should load with mock runtime");
    (engine, tmp)
}

#[test]
fn test_process_chunk_blank_endpoint_finalizes_without_vad() {
    // No VAD attached: the decoder's blank-run heuristic is the only
    // endpoint signal and finalizes the segment as before.
    let (engine, _tmp) = blank_run_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    let chunk = vec![0.0f32; 12800]; // one decode stride
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(
        segs.len(),
        1,
        "blank-run endpoint must finalize the segment"
    );
    assert!(segs[0].is_final);
    assert!(segs[0].speech_final);
    assert_eq!(segs[0].endpoint_reason, Some(EndpointReason::Blank));
    assert_eq!(segs[0].text, "hi");
}

#[test]
fn test_process_chunk_blank_endpoint_ignored_with_vad() {
    // With a VAD endpointer attached the VAD owns endpointing, so the
    // decoder's blank-run heuristic must NOT finalize the segment —
    // otherwise a `--vad-min-silence-ms` above ~600ms would be
    // unreachable (the decoder would cut the segment first).
    let (engine, _tmp) = blank_run_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    state.vad_endpointer = Some(crate::vad::VadEndpointer::new(
        &crate::vad::VadConfig::default(),
    ));
    let chunk = vec![0.0f32; 12800];
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segs.len(), 1, "decoded words still surface as a partial");
    assert!(
        !segs[0].is_final,
        "blank-run must not finalize while a VAD owns endpointing"
    );
    assert!(!segs[0].speech_final);
    assert!(segs[0].endpoint_reason.is_none());
    assert_eq!(segs[0].text, "hi");
}

/// Mock engine whose encoder input shape matches a full 2.5 s window
/// (STREAM_MAX_WINDOW_SAMPLES → 249 mel frames), so we can hit `over_cap`
/// in a single `process_chunk` without multi-stride buffering.
/// `checked_encoder = false` skips the encoder's input-shape check, for tests
/// whose window legitimately grows past the cap (stable-prefix no-commit
/// waits).
fn blank_run_engine_window_cap_mode(checked_encoder: bool) -> (Engine, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    std::fs::write(dir.join("v3_rnnt_encoder_int8.onnx"), b"").unwrap();
    std::fs::write(dir.join("v3_rnnt_decoder.onnx"), b"").unwrap();
    std::fs::write(dir.join("v3_rnnt_joint.onnx"), b"").unwrap();
    std::fs::write(dir.join("v3_vocab.txt"), "\u{2581}hi\n<blk>\n").unwrap();

    // (40000 - N_FFT) / HOP_LENGTH + 1 = 249 mel frames @ 16 kHz.
    const MEL_FRAMES: usize = 249;
    const ENC_LEN: usize = 16;

    let encoder_outputs = || {
        vec![
            Tensor::new(
                Shape::new(vec![1, ENC_DIM, ENC_LEN]),
                TensorData::F32(vec![0.0; ENC_DIM * ENC_LEN]),
            )
            .unwrap(),
            Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![ENC_LEN as i64])).unwrap(),
        ]
    };
    let encoder = if checked_encoder {
        MockSession::new(
            vec![Shape::new(vec![1, 64, MEL_FRAMES]), Shape::new(vec![1])],
            encoder_outputs(),
        )
    } else {
        MockSession::unconstrained(encoder_outputs())
    };

    let mut sessions: HashMap<String, Arc<MockSession>> = HashMap::new();
    sessions.insert("v3_rnnt_encoder_int8".into(), Arc::new(encoder));
    sessions.insert(
        "v3_rnnt_decoder".into(),
        Arc::new(MockSession::new(
            vec![
                Shape::new(vec![1, 1]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                Shape::new(vec![1, 1, PRED_HIDDEN]),
            ],
            vec![
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
                Tensor::new(
                    Shape::new(vec![1, 1, PRED_HIDDEN]),
                    TensorData::F32(vec![0.0; PRED_HIDDEN]),
                )
                .unwrap(),
            ],
        )),
    );
    sessions.insert(
        "v3_rnnt_joint".into(),
        Arc::new(
            MockSession::new(
                vec![
                    Shape::new(vec![1, ENC_DIM, 1]),
                    Shape::new(vec![1, PRED_HIDDEN, 1]),
                ],
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![0.0; 2])).unwrap(),
                ],
            )
            .with_script(vec![
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![2.0, 0.0]))
                        .unwrap(),
                ],
                vec![
                    Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(vec![0.0, 2.0]))
                        .unwrap(),
                ],
            ]),
        ),
    );
    let factory = Box::new(MockFactory::new(sessions));
    let engine = crate::test_support::load_rnnt_engine_with_factory(dir, 1, factory)
        .expect("engine should load with mock runtime");
    (engine, tmp)
}

/// Shape-checked variant (legacy behavior): the encoder accepts exactly the
/// 249-frame 2.5 s window.
fn blank_run_engine_window_cap() -> (Engine, tempfile::TempDir) {
    blank_run_engine_window_cap_mode(true)
}

// 2.5 s of mel FFT plus the decode loop does not finish inside the
// nightly Miri budget. The cap behaviour still runs on every native test.
#[test]
#[cfg_attr(miri, ignore = "2.5 s of mel FFT does not finish under Miri")]
fn test_process_chunk_window_cap_emits_partial_not_final() {
    // Hitting STREAM_MAX_WINDOW must commit a stable prefix and emit a
    // non-final partial — never speech_final. Voice assistants treat
    // every final as a command; cap-as-final was the Irene bug.
    let (engine, _tmp) = blank_run_engine_window_cap();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    // Attach a VAD endpointer so the blank-run heuristic does not fire
    // first; the cap path is what we exercise.
    state.vad_endpointer = Some(crate::vad::VadEndpointer::new(
        &crate::vad::VadConfig::default(),
    ));
    // One chunk at the window cap (2.5 s @ 16 kHz).
    let chunk = vec![0.0f32; 16000 * 5 / 2];
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segs.len(), 1, "cap must still surface decoded text");
    assert!(
        !segs[0].is_final,
        "window cap must not emit is_final (got final text={:?})",
        segs[0].text
    );
    assert!(!segs[0].speech_final);
    assert!(segs[0].endpoint_reason.is_none());
    assert_eq!(segs[0].text, "hi");
    // Committed prefix survives after cap commit + slide.
    assert!(
        !state.assembler.is_empty(),
        "stable prefix must remain after cap commit"
    );
}

#[test]
#[cfg_attr(miri, ignore = "2.5 s of mel FFT does not finish under Miri")]
fn test_process_chunk_configured_window_defers_cap() {
    // With the window cap raised to 7.5 s, a 2.5 s chunk must NOT trigger the
    // cap path: no stable-prefix commit, no slide (context stays zero).
    let (engine, _tmp) = blank_run_engine_window_cap();
    let engine = engine.with_stream_max_window_secs(7.5);
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    state.vad_endpointer = Some(crate::vad::VadEndpointer::new(
        &crate::vad::VadConfig::default(),
    ));
    let chunk = vec![0.0f32; 16000 * 5 / 2];
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segs.len(), 1, "stride decode still surfaces a partial");
    assert!(!segs[0].is_final);
    assert_eq!(segs[0].text, "hi");
    assert_eq!(
        state.context_samples, 0,
        "no slide may happen below the configured cap"
    );
    assert_eq!(state.window_start_samples, 0);
}

#[test]
fn test_process_chunk_assistant_mode_ignores_blank_without_vad() {
    let (engine, _tmp) = blank_run_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    state.endpoint_mode = EndpointMode::Assistant;
    let chunk = vec![0.0f32; 12800];
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segs.len(), 1);
    assert!(
        !segs[0].is_final,
        "assistant mode must not finalize on blank-run alone"
    );
    assert_eq!(segs[0].text, "hi");
}

#[test]
fn test_process_chunk_manual_mode_never_auto_finalizes() {
    let (engine, _tmp) = blank_run_engine();
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    state.endpoint_mode = EndpointMode::Manual;
    // Even with a synthetic VAD fire, Manual must not close.
    // We only have blank-run here; Manual ignores it too.
    let chunk = vec![0.0f32; 12800];
    let segs = engine
        .process_chunk(&chunk, &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segs.len(), 1);
    assert!(!segs[0].is_final);
}

#[test]
fn test_flush_state_marks_stop_endpoint_reason() {
    let (engine, _tmp) = blank_run_engine();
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

// ---------------------------------------------------------------------------
// Stable-prefix commit / anchored slide geometry (pure, no sessions needed)
// ---------------------------------------------------------------------------

fn bare_state(
    words: Vec<WordInfo>,
    window_start: usize,
    buf_len: usize,
    ctx: usize,
) -> crate::inference::StreamingState {
    crate::inference::StreamingState {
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
        #[cfg(feature = "diarization")]
        diarization_state: None,
    }
}

fn w(word: &str, start: f64, end: f64) -> WordInfo {
    WordInfo::new(word, start, end, 0.9, None)
}

#[test]
fn test_cap_commit_stable_prefix_commits_agreed_prefix_within_horizon() {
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

#[test]
fn test_cap_commit_stable_prefix_horizon_blocks_edge_word() {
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

#[test]
fn test_cap_commit_stable_prefix_streak_forces_prehorizon_commit() {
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

#[test]
fn test_slide_anchored_keeps_left_context_and_boundary() {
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

#[test]
fn test_slide_anchored_snaps_to_first_live_word() {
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

#[test]
fn test_slide_anchored_no_anchor_is_noop() {
    let mut st = bare_state(vec![w("a", 0.0, 0.5)], 0, 16000 * 3, 0);
    Engine::slide_streaming_window_anchored(&mut st, None);
    assert_eq!(st.window_start_samples, 0);
    assert_eq!(st.audio_buffer.len(), 16000 * 3);
    assert_eq!(st.context_samples, 0);
}

#[test]
fn test_predecoded_source_budget_rejects_before_inference() {
    use crate::error::GigasttError;
    use crate::inference::{TranscribeRequest, TranscribeSource};
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 101];
    let channels = vec![vec![0.0; 50], samples.clone()];
    for source in [
        TranscribeSource::Samples(&samples),
        TranscribeSource::Channels(&channels),
    ] {
        let req = TranscribeRequest::new(source).with_max_audio_secs(Some(100.0 / 16000.0));
        assert!(matches!(
            engine.transcribe_request(req, &mut guard),
            Err(GigasttError::AudioTooLong { .. })
        ));
    }
}

#[test]
fn test_predecoded_source_budget_accepts_exact_limit_and_default_conventions() {
    use crate::inference::{TranscribeRequest, TranscribeSource};
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 100];
    let channels = vec![samples.clone(), samples.clone()];
    for limit in [
        None,
        Some(100.0 / 16000.0),
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        for source in [
            TranscribeSource::Samples(&samples),
            TranscribeSource::Channels(&channels),
        ] {
            engine
                .transcribe_request(
                    TranscribeRequest::new(source).with_max_audio_secs(limit),
                    &mut guard,
                )
                .unwrap();
        }
    }
}

#[test]
fn test_predecoded_source_budget_preserves_controls_on_rejection() {
    use crate::error::GigasttError;
    use crate::inference::{TranscribeRequest, TranscribeSource, TranscriptSnapshot};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 101];
    let progress = Arc::new(AtomicU64::new(77));
    let partial = Arc::new(TranscriptSnapshot::default());
    partial.store(crate::inference::TranscriptSegment::empty_final());
    let prior = serde_json::to_value(partial.get().unwrap()).unwrap();
    for cancelled in [false, true] {
        let req = TranscribeRequest::new(TranscribeSource::Samples(&samples))
            .with_max_audio_secs(Some(100.0 / 16000.0))
            .with_progress(Some(progress.clone()))
            .with_partial(Some(partial.clone()))
            .with_abort(Some(Arc::new(AtomicBool::new(cancelled))));
        let err = engine.transcribe_request(req, &mut guard).unwrap_err();
        if cancelled {
            assert!(matches!(err, GigasttError::Cancelled));
        } else {
            assert!(matches!(err, GigasttError::AudioTooLong { .. }));
        }
        assert_eq!(progress.load(Ordering::Relaxed), 77);
        assert_eq!(serde_json::to_value(partial.get().unwrap()).unwrap(), prior);
    }
}

#[test]
#[cfg(feature = "file-decode")]
fn test_source_budget_encoded_and_predecoded_boundaries_match() {
    use crate::error::GigasttError;
    use crate::inference::{TranscribeRequest, TranscribeSource};
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    for count in [100, 101] {
        let pcm = vec![0.0; count];
        let channels = vec![pcm.clone()];
        let wav = bytes::Bytes::from(crate::test_support::pcm16_wav(&vec![0; count], 16000));
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), &wav).unwrap();
        let path = file.path().to_str().unwrap();
        for source in [
            TranscribeSource::Path(path),
            TranscribeSource::Bytes(wav.clone()),
            TranscribeSource::Samples(&pcm),
            TranscribeSource::Channels(&channels),
            TranscribeSource::ChannelStreams {
                data: wav.clone(),
                channels: 1,
            },
        ] {
            let result = engine.transcribe_request(
                TranscribeRequest::new(source).with_max_audio_secs(Some(100.0 / 16000.0)),
                &mut guard,
            );
            if count == 100 {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert!(
                    matches!(result, Err(GigasttError::AudioTooLong { .. })),
                    "{result:?}"
                );
            }
        }
    }
}

#[test]
fn test_moving_edge_hypotheses_disprove_retained_audio_cap() {
    use crate::inference::windows::{STREAM_DECODE_STRIDE_SAMPLES, STREAM_MAX_WINDOW_SAMPLES};
    let mut state = bare_state(vec![], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    state.endpoint_mode = EndpointMode::Manual;
    for step in 0..120 {
        state
            .audio_buffer
            .resize(state.audio_buffer.len() + STREAM_DECODE_STRIDE_SAMPLES, 0.0);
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

#[test]
fn test_retention_fixed_timestamp_eventually_leaves_horizon() {
    use crate::inference::windows::{STREAM_DECODE_STRIDE_SAMPLES, STREAM_MAX_WINDOW_SAMPLES};
    let mut state = bare_state(vec![w("word", 2.0, 2.4)], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    for _ in 0..3 {
        state
            .audio_buffer
            .resize(state.audio_buffer.len() + STREAM_DECODE_STRIDE_SAMPLES, 0.0);
        state.agreed_prefix = 0;
        if Engine::cap_commit_stable_prefix(&mut state) > 0 {
            Engine::slide_streaming_window_anchored(&mut state, None);
        }
    }
    assert_eq!(state.assembler.committed_coverage_end(), Some(2.4));
    assert!(state.window_start_samples > 0);
}

#[test]
fn test_retention_drifting_agreed_word_remains_uncommittable() {
    use crate::inference::windows::{STREAM_DECODE_STRIDE_SAMPLES, STREAM_MAX_WINDOW_SAMPLES};
    let mut state = bare_state(vec![], 0, STREAM_MAX_WINDOW_SAMPLES, 0);
    for _ in 0..60 {
        state
            .audio_buffer
            .resize(state.audio_buffer.len() + STREAM_DECODE_STRIDE_SAMPLES, 0.0);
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

#[test]
fn test_retention_silence_slides_to_left_context() {
    use crate::inference::windows::{
        STREAM_DECODE_STRIDE_SAMPLES, STREAM_LEFT_CONTEXT_SAMPLES, STREAM_MAX_WINDOW_SAMPLES,
    };
    let mut state = bare_state(vec![], 0, 0, 0);
    state.endpoint_mode = EndpointMode::Manual;
    for _ in 0..120 {
        state
            .audio_buffer
            .resize(state.audio_buffer.len() + STREAM_DECODE_STRIDE_SAMPLES, 0.0);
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

#[test]
fn test_stream_endpoint_duration_boot_default_and_session_isolation() {
    use crate::inference::EndpointSilence;
    let (engine, _tmp) = blank_run_engine();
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
    assert!(!Engine::speech_endpoint(
        EndpointMode::Auto,
        true,
        false,
        true
    ));
    assert!(!Engine::speech_endpoint(
        EndpointMode::Manual,
        true,
        true,
        false
    ));
    assert!(!Engine::speech_endpoint(
        EndpointMode::Assistant,
        true,
        false,
        false
    ));
    assert!(Engine::speech_endpoint(
        EndpointMode::Auto,
        false,
        true,
        true
    ));
}

#[test]
fn test_blank_only_window_finishes_previously_committed_utterance() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let mut state = engine.create_state(false);
    state.endpoint_silence = crate::inference::EndpointSilence::new(40).unwrap();
    state.assembler.append(vec![w("earlier", 0.0, 0.1)]);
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

// Mock CPU sessions verify precision, frontend and single-pass decoding.
mod precision_greedy {
    use super::*;
    use crate::error::GigasttError;

    #[test]
    fn test_precision_greedy_loaded_e2e_ort_int8_ignores_candle_build_feature() {
        let (engine, _tmp) = tiny_mock_engine_variant(crate::model::ModelVariant::E2eRnnt);
        assert_eq!(engine.execution_provider, "cpu");
        assert!(
            engine.int8,
            "actual ORT INT8 precision must not depend on compiled Candle support"
        );
        assert_eq!(
            engine.features.compute(&frontend_signal()),
            crate::inference::FeatureExtractor::new().compute(&frontend_signal())
        );
    }

    struct GapJoiner(Arc<std::sync::atomic::AtomicUsize>);

    impl crate::runtime::RuntimeSession for GapJoiner {
        fn run(&self, _inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
            let call = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let logits = if call == 0 || call == 41 {
                vec![10.0, 0.0]
            } else {
                vec![0.0, 10.0]
            };
            Ok(vec![
                Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(logits)).unwrap(),
            ])
        }
    }

    #[test]
    fn test_precision_greedy_long_gap_never_starts_secondary_search() {
        for int8 in [false, true] {
            let (engine, _tmp) = precision_engine(int8);
            let mut guard = engine.pool.checkout_blocking().unwrap();
            guard.encoder = Box::new(MockSession::unconstrained(vec![
                Tensor::new(
                    Shape::new(vec![1, ENC_DIM, 60]),
                    TensorData::F32(vec![0.0; ENC_DIM * 60]),
                )
                .unwrap(),
                Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![60])).unwrap(),
            ]));
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            guard.joiner = Some(Box::new(GapJoiner(Arc::clone(&calls))));
            let words = engine
                .decode_words(&vec![0.25; 38400], &mut guard, None, Default::default())
                .unwrap();
            assert_eq!(words.len(), 2);
            assert_eq!(
                calls.load(std::sync::atomic::Ordering::SeqCst),
                62,
                "60 blanks plus two labels, int8={int8}"
            );
        }
    }

    #[test]
    fn test_precision_greedy_encoder_failure_and_cancellation_propagate() {
        for int8 in [true, false] {
            let (engine, _tmp) = precision_engine(int8);
            let mut guard = engine.pool.checkout_blocking().unwrap();
            capture_dynamic_encoder(&mut guard);
            let calls = observe_encoder(&mut guard, Some(1));
            let error = engine
                .decode_words(&frontend_signal(), &mut guard, None, Default::default())
                .unwrap_err();
            assert!(matches!(error, GigasttError::Inference { .. }));
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

            capture_dynamic_encoder(&mut guard);
            let calls = observe_encoder(&mut guard, None);
            let abort = || calls.load(std::sync::atomic::Ordering::SeqCst) >= 1;
            let error = engine
                .decode_words(
                    &frontend_signal(),
                    &mut guard,
                    None,
                    crate::inference::engine::DecodeControls {
                        abort: Some(&abort),
                        ..Default::default()
                    },
                )
                .unwrap_err();
            assert!(matches!(error, GigasttError::Cancelled));
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
    }

    fn precision_engine(int8: bool) -> (Engine, tempfile::TempDir) {
        let (engine, tmp) = tiny_mock_engine();
        let engine = Engine::from_loaded_parts(crate::inference::engine::LoadedParts {
            pool: engine.pool,
            batch_pool: engine.batch_pool,
            tokenizer: engine.tokenizer,
            variant: crate::model::ModelVariant::E2eRnnt,
            int8,
            ane_encoder: false,
            execution_provider: "cpu",
            #[cfg(feature = "diarization")]
            speaker_encoder: None,
        });
        (engine, tmp)
    }

    #[test]
    fn test_precision_greedy_int8_uses_one_legacy_encoder_pass() {
        let (engine, _tmp) = precision_engine(true);
        let samples = frontend_signal();
        let expected = crate::inference::FeatureExtractor::new().compute(&samples);
        assert_eq!(engine.features.compute(&samples), expected);
        let mut guard = engine.pool.checkout_blocking().unwrap();
        let captured = capture_dynamic_encoder(&mut guard);
        engine
            .decode_words(&samples, &mut guard, None, Default::default())
            .unwrap();
        let runs = captured.lock().unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0][0],
            expected.0.into_iter().map(f64::from).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_precision_greedy_fp32_uses_one_author_encoder_pass() {
        let (engine, _tmp) = precision_engine(false);
        let samples = frontend_signal();
        let author =
            crate::inference::FeatureExtractor::for_variant(engine.variant).compute(&samples);
        assert_ne!(
            author.0,
            crate::inference::FeatureExtractor::new()
                .compute(&samples)
                .0
        );
        assert_eq!(engine.features.compute(&samples), author);
        let mut guard = engine.pool.checkout_blocking().unwrap();
        let captured = capture_dynamic_encoder(&mut guard);
        engine
            .decode_words(&samples, &mut guard, None, Default::default())
            .unwrap();
        let runs = captured.lock().unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0][0],
            author.0.into_iter().map(f64::from).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_precision_greedy_unchanged_result_has_no_duplicate_partial() {
        let (engine, _tmp) = tiny_mock_engine();
        let mut guard = engine.pool.checkout_blocking().unwrap();
        guard.encoder = Box::new(MockSession::unconstrained(vec![
            Tensor::new(
                Shape::new(vec![1, ENC_DIM, 1]),
                TensorData::F32(vec![0.0; ENC_DIM]),
            )
            .unwrap(),
            Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![1])).unwrap(),
        ]));
        let calls = observe_encoder(&mut guard, None);
        let partials = std::cell::Cell::new(0);
        let publish = |_: crate::inference::engine::WordUpdate| partials.set(partials.get() + 1);
        let ctl = crate::inference::engine::DecodeControls {
            on_partial: Some(&publish),
            ..Default::default()
        };
        engine
            .decode_words(&vec![0.0; 40 * 16000], &mut guard, None, ctl)
            .unwrap();
        let windows = calls.load(std::sync::atomic::Ordering::SeqCst);
        assert!(windows > 1);
        assert_eq!(
            partials.get(),
            windows,
            "an unchanged final result must not republish the last window"
        );
    }

    struct ObservedEncoder {
        inner: Box<dyn crate::runtime::RuntimeSession>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
        fail_call: Option<usize>,
    }

    impl crate::runtime::RuntimeSession for ObservedEncoder {
        fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            if self.fail_call == Some(call) {
                return Err(crate::runtime::RuntimeError::InferenceFailed(
                    "injected encoder failure".into(),
                ));
            }
            self.inner.run(inputs)
        }
    }

    fn observe_encoder(
        triplet: &mut crate::inference::pool::SessionTriplet,
        fail_call: Option<usize>,
    ) -> Arc<std::sync::atomic::AtomicUsize> {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let inner = std::mem::replace(
            &mut triplet.encoder,
            Box::new(MockSession::unconstrained(vec![])),
        );
        triplet.encoder = Box::new(ObservedEncoder {
            inner,
            calls: calls.clone(),
            fail_call,
        });
        calls
    }

    type CapturedRuns = Arc<std::sync::Mutex<Vec<Vec<Vec<f64>>>>>;

    struct CapturingSession {
        inner: Box<dyn crate::runtime::RuntimeSession>,
        inputs: CapturedRuns,
    }

    impl crate::runtime::RuntimeSession for CapturingSession {
        fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
            use crate::runtime::tensor::TensorDataView;
            let values = inputs
                .iter()
                .map(|t| match t.view().data() {
                    TensorDataView::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
                    TensorDataView::I64(v) => v.iter().map(|&x| x as f64).collect(),
                    _ => panic!("unexpected mock input type"),
                })
                .collect();
            self.inputs.lock().unwrap().push(values);
            self.inner.run(inputs)
        }
    }

    fn capture_session(session: &mut Box<dyn crate::runtime::RuntimeSession>) -> CapturedRuns {
        let inputs = Arc::new(std::sync::Mutex::new(Vec::new()));
        let inner = std::mem::replace(session, Box::new(MockSession::unconstrained(vec![])));
        *session = Box::new(CapturingSession {
            inner,
            inputs: inputs.clone(),
        });
        inputs
    }

    fn frontend_capture_engine() -> (Engine, tempfile::TempDir) {
        let (mut engine, tmp) = tiny_mock_engine();
        engine.variant = crate::model::ModelVariant::E2eRnnt;
        engine.features = crate::inference::FeatureExtractor::for_variant(engine.variant);
        (engine, tmp)
    }

    fn capture_dynamic_encoder(
        triplet: &mut crate::inference::pool::SessionTriplet,
    ) -> CapturedRuns {
        triplet.encoder = Box::new(MockSession::unconstrained(vec![
            Tensor::new(
                Shape::new(vec![1, ENC_DIM, 1]),
                TensorData::F32(vec![0.0; ENC_DIM]),
            )
            .unwrap(),
            Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![1])).unwrap(),
        ]));
        capture_session(&mut triplet.encoder)
    }

    fn frontend_signal() -> Vec<f32> {
        (0..3200)
            .map(|i| ((i as f32 * 0.17).sin() + (i as f32 * 0.031).cos()) * 0.17)
            .collect()
    }

    #[test]
    fn test_precision_greedy_streaming_keeps_single_legacy_pass() {
        let (engine, _tmp) = frontend_capture_engine();
        let mut guard = engine.pool.checkout_blocking().unwrap();
        let calls = capture_dynamic_encoder(&mut guard);
        let mut state = engine.create_state(false);
        state.audio_buffer = frontend_signal();
        let (legacy, _) = crate::inference::FeatureExtractor::new().compute(&state.audio_buffer);
        engine.decode_window(&mut state, &mut guard).unwrap();
        let inputs = calls.lock().unwrap();
        assert_eq!(inputs.len(), 1);
        assert_eq!(
            inputs[0][0],
            legacy.into_iter().map(f64::from).collect::<Vec<_>>()
        );
    }
}
