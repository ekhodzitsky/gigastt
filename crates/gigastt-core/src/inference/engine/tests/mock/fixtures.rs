//! Shape-checked model-free RNNT fixtures shared by file and endpoint tests.
use super::*;
use crate::inference::PRED_HIDDEN;
use crate::model::ModelVariant;
use crate::runtime::mock::MockFactory;
use std::collections::HashMap;

fn decoder() -> MockSession {
    let hidden = Shape::new(vec![1, 1, PRED_HIDDEN]);
    let output = Tensor::new(hidden.clone(), TensorData::F32(vec![0.; PRED_HIDDEN])).unwrap();
    MockSession::new(
        vec![Shape::new(vec![1, 1]), hidden.clone(), hidden],
        vec![output; 3],
    )
}

pub(super) fn encoder_outputs(frames: usize) -> Vec<Tensor> {
    vec![
        Tensor::new(
            Shape::new(vec![1, ENC_DIM, frames]),
            TensorData::F32(vec![0.; ENC_DIM * frames]),
        )
        .unwrap(),
        Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![frames as i64])).unwrap(),
    ]
}

fn joint(scripted: bool) -> MockSession {
    let logits =
        |scores| vec![Tensor::new(Shape::new(vec![1, 1, 2]), TensorData::F32(scores)).unwrap()];
    let session = MockSession::new(
        vec![
            Shape::new(vec![1, ENC_DIM, 1]),
            Shape::new(vec![1, PRED_HIDDEN, 1]),
        ],
        logits(vec![0.; 2]),
    );
    if scripted {
        // Token 0 ("▁hi") wins once. Each later call emits blank (ID 1).
        session.with_script(vec![logits(vec![2., 0.]), logits(vec![0., 2.])])
    } else {
        session
    }
}

fn load(
    variant: ModelVariant,
    mel_frames: usize,
    encoded: usize,
    joiner: MockSession,
) -> (Engine, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    let prefix = if variant == ModelVariant::E2eRnnt {
        for suffix in ["encoder_int8", "decoder", "joint"] {
            std::fs::write(dir.join(format!("v3_e2e_rnnt_{suffix}.onnx")), b"").unwrap();
        }
        std::fs::write(dir.join("v3_e2e_rnnt_vocab.txt"), "▁hi\n<blk>\n").unwrap();
        "v3_e2e_rnnt"
    } else {
        crate::test_support::write_rnnt_layout(dir).unwrap();
        "v3_rnnt"
    };
    let engine = load_scripted(dir, prefix, (mel_frames, encoded), joiner)
        .expect("engine should load with mock runtime");
    (engine, tmp)
}

fn load_scripted(
    dir: &std::path::Path,
    prefix: &str,
    (mel_frames, encoded): (usize, usize),
    joiner: MockSession,
) -> anyhow::Result<Engine> {
    let encoder = |frames, count| {
        MockSession::new(
            vec![Shape::new(vec![1, 64, frames]), Shape::new(vec![1])],
            encoder_outputs(count),
        )
    };
    // CoreML probes one second of silence (99 mel frames) during load.
    // The probe must not consume the first token of the test script.
    let sessions = HashMap::from([
        (format!("{prefix}_encoder_int8"), Arc::new(encoder(99, 1))),
        (format!("{prefix}_decoder"), Arc::new(decoder())),
        (format!("{prefix}_joint"), Arc::new(joint(false))),
    ]);
    let factory = Box::new(MockFactory::new(sessions));
    let engine = crate::test_support::load_rnnt_engine_with_factory(dir, 1, factory)?;
    let mut slot = engine.pool.checkout_blocking()?;
    slot.encoder = Box::new(encoder(mel_frames, encoded));
    slot.joiner = Some(Box::new(joiner));
    Ok(engine)
}

pub(super) fn tiny_mock_engine_variant(variant: ModelVariant) -> (Engine, tempfile::TempDir) {
    load(variant, 1, 1, joint(false))
}

pub(super) fn tiny_mock_engine() -> (Engine, tempfile::TempDir) {
    tiny_mock_engine_variant(ModelVariant::Rnnt)
}

/// One stride (12,800 samples) yields 79 mel frames, a full 2.5 s window 249.
/// After the first token, 16 consecutive blanks cross the 15-frame threshold.
pub(super) fn blank_run_engine(mel_frames: usize) -> (Engine, tempfile::TempDir) {
    load(ModelVariant::Rnnt, mel_frames, 16, joint(true))
}

pub(super) fn number_segment(
    boot: Option<bool>,
    session: Option<bool>,
) -> crate::inference::TranscriptSegment {
    let (engine, _tmp) = tiny_mock_engine();
    let engine = match boot {
        Some(on) => engine.with_itn(on),
        None => engine,
    };
    let mut state = engine.create_state(false);
    if session.is_some() {
        state.itn = session;
    }
    state.assembler.set_words(vec![
        super::super::word("двадцать", 0., 0.4),
        super::super::word("один", 0.4, 0.8),
    ]);
    engine.flush_state(&mut state).expect("flush")
}

pub(super) fn decode_stride(
    mode: Option<EndpointMode>,
    vad: bool,
) -> crate::inference::TranscriptSegment {
    let (engine, _tmp) = blank_run_engine(79);
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    if let Some(mode) = mode {
        state.endpoint_mode = mode;
    }
    if vad {
        state.vad_endpointer = Some(crate::vad::VadEndpointer::new(&Default::default()));
    }
    let mut segments = engine
        .process_chunk(&vec![0.0; 12800], &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segments.len(), 1);
    segments.remove(0)
}

pub(super) fn decode_cap(
    seconds: Option<f64>,
) -> (
    crate::inference::TranscriptSegment,
    crate::inference::StreamingState,
) {
    let (engine, _tmp) = blank_run_engine(249);
    let engine = match seconds {
        Some(value) => engine.with_stream_max_window_secs(value),
        None => engine,
    };
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let mut state = engine.create_state(false);
    state.vad_endpointer = Some(crate::vad::VadEndpointer::new(&Default::default()));
    let mut segments = engine
        .process_chunk(&vec![0.; 16000 * 5 / 2], &mut state, &mut guard)
        .expect("mock decode must not error");
    assert_eq!(segments.len(), 1);
    (segments.remove(0), state)
}
