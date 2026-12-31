//! Sidecar observations and scripted RNNT sessions.
use super::*;
use crate::runtime::{RuntimeError, RuntimeSession};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(super) fn with_admission(blank: bool) -> (Engine, tempfile::TempDir) {
    let (mut engine, tmp) = crate::test_support::rnnt_engine();
    attach(&mut engine, blank);
    (engine, tmp)
}

pub(super) fn outputs(blank: bool) -> Vec<Tensor> {
    let mut logits = vec![-10.0; 2 * 71];
    logits[70] = 0.0;
    logits[71 + if blank { 70 } else { 0 }] = 0.0;
    vec![
        Tensor::new_checked(Shape::new(vec![1, 2, 71]), TensorData::F32(logits)),
        Tensor::new_checked(Shape::new(vec![1]), TensorData::I64(vec![2])),
    ]
}
pub(super) fn attach(engine: &mut Engine, blank: bool) {
    let (mut sidecar, _tmp) = crate::test_support::rnnt_engine();
    sidecar.variant = ModelVariant::MlCtcLarge;
    sidecar.tokenizer = Tokenizer::from_tokens(
        (0..71)
            .map(|i| {
                if i == 70 {
                    "<blk>".into()
                } else {
                    format!("t{i}")
                }
            })
            .collect(),
    );
    sidecar.pool.checkout_blocking().unwrap().encoder =
        Box::new(MockSession::unconstrained(outputs(blank)));
    engine.attach_ctc_speech_admission(sidecar).unwrap();
}

pub(super) fn set_sidecar_encoder(engine: &Engine, encoder: impl RuntimeSession) {
    let sidecar = engine.speech_admission.as_ref().unwrap();
    sidecar.pool.checkout_blocking().unwrap().encoder = Box::new(encoder);
}

pub(super) struct CaptureAdmission {
    pub(super) seen: Arc<Mutex<Vec<Vec<Tensor>>>>,
    pub(super) abort: Option<Arc<AtomicBool>>,
}
impl RuntimeSession for CaptureAdmission {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        self.seen.lock().unwrap().push(inputs.to_vec());
        if let Some(abort) = &self.abort {
            abort.store(true, Ordering::Relaxed);
        }
        Ok(outputs(true))
    }
}

pub(super) fn cancel_on_admission(engine: &Engine) -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    set_sidecar_encoder(
        engine,
        CaptureAdmission {
            seen: Default::default(),
            abort: Some(flag.clone()),
        },
    );
    flag
}

struct TailAdmission {
    trailing: usize,
    calls: Arc<AtomicUsize>,
}
impl RuntimeSession for TailAdmission {
    fn run(&self, _: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let frames = 22;
        let mut logits = vec![-10.0; frames * 71];
        for row in logits.as_chunks_mut::<71>().0 {
            row[70] = 0.0;
        }
        logits[(frames - self.trailing - 1) * 71] = 1.0;
        Ok(vec![
            Tensor::new_checked(Shape::new(vec![1, frames, 71]), TensorData::F32(logits)),
            Tensor::new_checked(Shape::new(vec![1]), TensorData::I64(vec![frames as i64])),
        ])
    }
}
pub(super) fn endpoint_rnnt(
    triplet: &mut SessionTriplet,
    token_frame: Option<usize>,
    frames: usize,
) {
    triplet.encoder = Box::new(MockSession::unconstrained(vec![
        Tensor::new_checked(
            Shape::new(vec![1, 768, frames]),
            TensorData::F32(vec![0.0; 768 * frames]),
        ),
        Tensor::new_checked(Shape::new(vec![1]), TensorData::I64(vec![frames as i64])),
    ]));
    let joint = |v| {
        vec![Tensor::new_checked(
            Shape::new(vec![1, 1, 2]),
            TensorData::F32(v),
        )]
    };
    let mut script = vec![joint(vec![0.0, 10.0]); token_frame.unwrap_or(1)];
    if token_frame.is_some() {
        script.push(joint(vec![10.0, 0.0]));
    }
    script.push(joint(vec![0.0, 10.0]));
    triplet.joiner = Some(Box::new(
        MockSession::unconstrained(joint(vec![0.0, 10.0])).with_script(script),
    ));
}
pub(super) fn attach_tail(engine: &mut Engine, trailing: usize) -> Arc<AtomicUsize> {
    attach(engine, false);
    let calls = Arc::new(AtomicUsize::new(0));
    set_sidecar_encoder(
        engine,
        TailAdmission {
            trailing,
            calls: calls.clone(),
        },
    );
    calls
}

pub(super) fn check_word_after_idle_cap(frame: usize) {
    let (engine, _tmp) = with_admission(true);
    let mut state = engine.create_state(false);
    let mut triplet = engine.pool.checkout_blocking().unwrap();
    engine
        .process_chunk(&vec![0.0; 51200], &mut state, &mut triplet)
        .unwrap();
    set_sidecar_encoder(&engine, MockSession::unconstrained(outputs(false)));
    endpoint_rnnt(&mut triplet, Some(frame), 2);
    engine
        .process_chunk(&vec![0.0; 12800], &mut state, &mut triplet)
        .unwrap();
    assert!(!state.assembler.is_empty());
    assert_eq!(state.assembler.live_word_count(), 1);
    assert_eq!(state.context_samples, 0);
}
