use std::{collections::HashMap, sync::Arc};

use super::*;
use crate::runtime::{
    RuntimeError,
    mock::{MockFactory, MockSession},
    tensor::{Tensor, TensorData},
};

fn tensor(dims: &[usize], data: TensorData) -> Tensor {
    Tensor::new_checked(Shape::new(dims.to_vec()), data)
}

fn valid_logits() -> Tensor {
    // hi, blank, tail. The final physical frame can lie outside the valid length.
    tensor(
        &[1, 3, 3],
        TensorData::F32(vec![4.0, -4.0, -4.0, -4.0, -4.0, 4.0, -4.0, 4.0, -4.0]),
    )
}

fn valid_length(length: i64) -> Tensor {
    tensor(&[1], TensorData::I64(vec![length]))
}

fn ctc_engine() -> (Engine, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // Load a custom encoder-only CTC manifest with a nonstandard vocabulary
    // through the same engine loader as a normal standalone model pack.
    std::fs::write(dir.join("custom-ctc.onnx"), b"").unwrap();
    std::fs::write(dir.join("vocab.txt"), "▁hi\n▁tail\n<blk>\n").unwrap();
    std::fs::write(
        dir.join(crate::model::MANIFEST_FILE),
        r#"
architecture = "ml_ctc"
[files]
encoder = "custom-ctc.onnx"
encoder_int8 = "custom-ctc.onnx"
vocab = "vocab.txt"
"#,
    )
    .unwrap();
    let factory = MockFactory::new(HashMap::from([(
        "custom-ctc".into(),
        Arc::new(MockSession::unconstrained(vec![
            valid_logits(),
            valid_length(2),
        ])),
    )]));
    let engine =
        Engine::load_with_factory(dir, None, 1, 1, 0, Box::new(factory), 1, true, "cpu").unwrap();
    assert_eq!(engine.variant, ModelVariant::MlCtc);
    assert_eq!(engine.tokenizer.vocab_size(), 3);
    (engine, tmp)
}

fn transcribe_ctc(outputs: Vec<Tensor>) -> Result<TranscribeResult, GigasttError> {
    let (engine, _tmp) = ctc_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    assert!(guard.decoder.is_none());
    assert!(guard.joiner.is_none());
    guard.encoder = Box::new(MockSession::unconstrained(outputs));
    engine.transcribe_samples(&[0.0; 4000], &mut guard)
}

#[test]
fn test_legacy_ctc_outputs_decode_only_valid_frames() {
    let baseline = transcribe_ctc(vec![valid_logits(), valid_length(2)]).unwrap();
    assert_eq!(baseline.text, "hi");
    assert_eq!(baseline.words.len(), 1);
    assert_eq!(baseline.words[0].start, 0.0);
    for length in [
        tensor(&[1], TensorData::I32(vec![2])),
        tensor(&[], TensorData::I64(vec![2])),
    ] {
        let actual = transcribe_ctc(vec![valid_logits(), length]).unwrap();
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(&baseline).unwrap()
        );
    }

    // Trailing non-consumed output metadata does not alter the two-output path.
    let extra = transcribe_ctc(vec![valid_logits(), valid_length(2), valid_length(99)]).unwrap();
    assert_eq!(
        serde_json::to_value(extra).unwrap(),
        serde_json::to_value(&baseline).unwrap()
    );
    assert_eq!(
        transcribe_ctc(vec![valid_logits(), valid_length(3)])
            .unwrap()
            .text,
        "hi tail"
    );
    assert!(
        transcribe_ctc(vec![valid_logits(), valid_length(0)])
            .unwrap()
            .words
            .is_empty()
    );
    let empty = tensor(&[1, 0, 3], TensorData::F32(vec![]));
    assert!(
        transcribe_ctc(vec![empty, valid_length(0)])
            .unwrap()
            .words
            .is_empty()
    );
}

#[test]
fn test_legacy_ctc_outputs_reject_incompatible_logits() {
    for logits in [
        tensor(&[3, 3], TensorData::F32(vec![0.0; 9])),
        tensor(&[2, 1, 3], TensorData::F32(vec![0.0; 6])),
        tensor(&[1, 2, 4], TensorData::F32(vec![0.0; 8])),
        tensor(&[1, 2, 0], TensorData::F32(vec![])),
        tensor(&[1, 3, 3], TensorData::I32(vec![0; 9])),
    ] {
        let error = transcribe_ctc(vec![logits, valid_length(1)]).unwrap_err();
        assert!(matches!(error, GigasttError::Inference { .. }), "{error:?}");
    }
}

#[test]
fn test_legacy_ctc_outputs_reject_incompatible_length_metadata() {
    for length in [
        tensor(&[0], TensorData::I64(vec![])),
        tensor(&[2], TensorData::I64(vec![1, 2])),
        tensor(&[1, 1], TensorData::I64(vec![1])),
        tensor(&[1], TensorData::F32(vec![1.0])),
        tensor(&[1], TensorData::I32(vec![-1])),
        valid_length(-1),
        valid_length(4),
    ] {
        let error = transcribe_ctc(vec![valid_logits(), length]).unwrap_err();
        assert!(matches!(error, GigasttError::Inference { .. }), "{error:?}");
    }
}

#[test]
fn test_legacy_ctc_outputs_require_length_metadata() {
    for outputs in [vec![], vec![valid_logits()]] {
        let error = transcribe_ctc(outputs).unwrap_err();
        assert!(matches!(error, GigasttError::Inference { .. }), "{error:?}");
    }
}

#[test]
fn test_legacy_ctc_outputs_typed_errors_before_beam_decode() {
    let (engine, _tmp) = ctc_engine();
    let engine = engine.with_hotwords(&[("hi".into(), 1.0)], 5.0);
    let biaser = engine
        .biaser
        .as_ref()
        .expect("CTC glossary enables beam decoder");
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let (features, num_frames) = engine.features.compute(&[0.0; 4000]);
    let mut state = DecoderState::new(engine.tokenizer.blank_id());
    guard.encoder = Box::new(MockSession::unconstrained(vec![
        tensor(&[3, 3], TensorData::F32(vec![0.0; 9])),
        valid_length(2),
    ]));
    let error = engine
        .run_inference(
            &mut guard,
            &features,
            num_frames,
            &mut state,
            0,
            false,
            Some(biaser),
            None,
        )
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<RuntimeError>(),
        Some(RuntimeError::InvalidShape { .. })
    ));

    guard.encoder = Box::new(MockSession::unconstrained(vec![
        valid_logits(),
        valid_length(4),
    ]));
    let error = engine
        .run_inference(
            &mut guard,
            &features,
            num_frames,
            &mut state,
            0,
            false,
            Some(biaser),
            None,
        )
        .unwrap_err();
    assert!(
        matches!(error.downcast_ref::<RuntimeError>(), Some(RuntimeError::InferenceFailed(message)) if message.contains("valid frame length"))
    );

    guard.encoder = Box::new(MockSession::unconstrained(vec![
        valid_logits(),
        valid_length(2),
    ]));
    let (words, _) = engine
        .run_inference(
            &mut guard,
            &features,
            num_frames,
            &mut state,
            0,
            false,
            Some(biaser),
            None,
        )
        .unwrap();
    assert_eq!(
        words
            .iter()
            .map(|word| word.word.as_str())
            .collect::<Vec<_>>(),
        ["hi"]
    );
}
