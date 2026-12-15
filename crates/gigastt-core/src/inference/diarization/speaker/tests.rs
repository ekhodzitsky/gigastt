use super::*;
use crate::runtime::RuntimeError;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Session {
    outputs: Vec<Tensor>,
    calls: Arc<AtomicUsize>,
}
impl RuntimeSession for Session {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].shape().dims(), &[1, 1, 80]);
        assert!(
            inputs[0]
                .view()
                .data()
                .as_f32()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        Ok(self.outputs.clone())
    }
}

#[test]
fn test_speaker_padding_normalization_and_pool_return() {
    let calls = Arc::new(AtomicUsize::new(0));
    let tensor = Tensor::new(Shape::new(vec![1, 256]), TensorData::F32(vec![1.0; 256])).unwrap();
    let encoder = SpeakerEmbedder::from_sessions(vec![Box::new(Session {
        outputs: vec![tensor],
        calls: calls.clone(),
    })]);
    for len in [0, 80, 400] {
        assert_eq!(
            encoder.embed(&vec![0.0; len]).unwrap(),
            vec![1.0 / 16.0; 256]
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

#[test]
fn test_speaker_invalid_outputs_return_errors_and_release_pool_slot() {
    for outputs in [
        vec![],
        vec![Tensor::new(Shape::new(vec![1]), TensorData::F32(vec![1.0])).unwrap()],
        vec![Tensor::new(Shape::new(vec![256]), TensorData::I64(vec![1; 256])).unwrap()],
    ] {
        let encoder = SpeakerEmbedder::from_sessions(vec![Box::new(Session {
            outputs,
            calls: Arc::new(AtomicUsize::new(0)),
        })]);
        assert!(encoder.embed(&[]).is_err());
        assert_eq!(encoder.sessions.available(), 1);
    }
}

#[test]
fn test_speaker_nonfinite_raw_output_preserves_silence_normalization() {
    let tensor = Tensor::new(Shape::new(vec![256]), TensorData::F32(vec![f32::NAN; 256])).unwrap();
    let encoder = SpeakerEmbedder::from_sessions(vec![Box::new(Session {
        outputs: vec![tensor],
        calls: Arc::new(AtomicUsize::new(0)),
    })]);
    assert_eq!(encoder.embed(&[]).unwrap(), vec![0.0; 256]);
}

#[test]
fn test_speaker_rejects_empty_pool_before_opening_model() {
    assert!(SpeakerEmbedder::load(Path::new("missing.onnx"), 0).is_err());
}
