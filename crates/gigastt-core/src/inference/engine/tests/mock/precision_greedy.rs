//! Mock CPU sessions pin precision, frontend selection and single-pass decoding.
use super::super::LoadedParts;
use super::*;
use crate::error::GigasttError;
use std::sync::atomic::{AtomicUsize, Ordering};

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

struct GapJoiner(Arc<AtomicUsize>);

impl crate::runtime::RuntimeSession for GapJoiner {
    fn run(&self, _inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
        let call = self.0.fetch_add(1, Ordering::SeqCst);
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
        guard.encoder = Box::new(MockSession::unconstrained(fixtures::encoder_outputs(60)));
        let calls = Arc::new(AtomicUsize::new(0));
        guard.joiner = Some(Box::new(GapJoiner(Arc::clone(&calls))));
        let words = engine
            .word_decoder(&mut guard, None, Default::default())
            .decode(&vec![0.25; 38400])
            .unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(
            calls.load(Ordering::SeqCst),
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
            .word_decoder(&mut guard, None, Default::default())
            .decode(&frontend_signal())
            .unwrap_err();
        assert!(matches!(error, GigasttError::Inference { .. }));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        capture_dynamic_encoder(&mut guard);
        let calls = observe_encoder(&mut guard, None);
        let abort = || calls.load(Ordering::SeqCst) >= 1;
        let error = engine
            .word_decoder(
                &mut guard,
                None,
                crate::inference::engine::DecodeControls {
                    abort: Some(&abort),
                    ..Default::default()
                },
            )
            .decode(&frontend_signal())
            .unwrap_err();
        assert!(matches!(error, GigasttError::Cancelled));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

fn precision_engine(int8: bool) -> (Engine, tempfile::TempDir) {
    let (engine, tmp) = tiny_mock_engine();
    let engine = Engine::from_loaded_parts(LoadedParts {
        pool: engine.pool,
        batch_pool: engine.batch_pool,
        tokenizer: engine.tokenizer,
        variant: crate::model::ModelVariant::E2eRnnt,
        int8,
        ane_encoder: false,
        execution_provider: "cpu",
        #[cfg(feature = "diarization-runtime")]
        speaker_encoder: None,
    });
    (engine, tmp)
}

fn assert_encoder_pass(engine: &Engine, samples: &[f32], expected: Vec<f32>) {
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let captured = capture_dynamic_encoder(&mut guard);
    engine
        .word_decoder(&mut guard, None, Default::default())
        .decode(samples)
        .unwrap();
    let runs = captured.lock().unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(
        runs[0][0],
        expected.into_iter().map(f64::from).collect::<Vec<_>>()
    );
}

#[test]
fn test_precision_greedy_int8_uses_one_legacy_encoder_pass() {
    let (engine, _tmp) = precision_engine(true);
    let samples = frontend_signal();
    let expected = crate::inference::FeatureExtractor::new().compute(&samples);
    assert_eq!(engine.features.compute(&samples), expected);
    assert_encoder_pass(&engine, &samples, expected.0);
}

#[test]
fn test_precision_greedy_fp32_uses_one_author_encoder_pass() {
    let (engine, _tmp) = precision_engine(false);
    let samples = frontend_signal();
    let author = crate::inference::FeatureExtractor::for_variant(engine.variant).compute(&samples);
    assert_ne!(
        author.0,
        crate::inference::FeatureExtractor::new()
            .compute(&samples)
            .0
    );
    assert_eq!(engine.features.compute(&samples), author);
    assert_encoder_pass(&engine, &samples, author.0);
}

#[test]
fn test_precision_greedy_unchanged_result_has_no_duplicate_partial() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    guard.encoder = Box::new(MockSession::unconstrained(fixtures::encoder_outputs(1)));
    let calls = observe_encoder(&mut guard, None);
    let partials = std::cell::Cell::new(0);
    let publish = |_: crate::inference::engine::WordUpdate| partials.set(partials.get() + 1);
    let ctl = crate::inference::engine::DecodeControls {
        on_partial: Some(&publish),
        ..Default::default()
    };
    engine
        .word_decoder(&mut guard, None, ctl)
        .decode(&vec![0.0; 40 * 16000])
        .unwrap();
    let windows = calls.load(Ordering::SeqCst);
    assert!(windows > 1);
    assert_eq!(
        partials.get(),
        windows,
        "an unchanged final result must not republish the last window"
    );
}

struct ObservedEncoder {
    inner: Box<dyn crate::runtime::RuntimeSession>,
    calls: Arc<AtomicUsize>,
    fail_call: Option<usize>,
}

impl crate::runtime::RuntimeSession for ObservedEncoder {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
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
) -> Arc<AtomicUsize> {
    let calls = Arc::new(AtomicUsize::new(0));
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

fn capture_dynamic_encoder(triplet: &mut crate::inference::pool::SessionTriplet) -> CapturedRuns {
    triplet.encoder = Box::new(MockSession::unconstrained(fixtures::encoder_outputs(1)));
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
