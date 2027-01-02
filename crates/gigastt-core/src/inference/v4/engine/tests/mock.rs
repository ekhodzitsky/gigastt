use super::{LanguageHint, V4FrameGrid, logits, predictor_outputs};
use crate::inference::v4::encoder::Encoded;
use crate::runtime::{
    RuntimeError, RuntimeSession,
    tensor::{Shape, Tensor, TensorData},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub(super) struct MockSession<F>(pub(super) F);
impl<F> RuntimeSession for MockSession<F>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>, RuntimeError> + Send + Sync + 'static,
{
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        (self.0)(inputs)
    }
}
pub(super) fn f32s(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::new(Shape::new(shape.to_vec()), TensorData::F32(data)).unwrap()
}
pub(super) fn i64s(shape: &[usize], data: Vec<i64>) -> Tensor {
    Tensor::new(Shape::new(shape.to_vec()), TensorData::I64(data)).unwrap()
}
pub(super) fn multilingual_encoder(hint: LanguageHint) -> impl RuntimeSession {
    MockSession(move |inputs: &[Tensor]| {
        assert_eq!(inputs.len(), 3);
        assert_eq!(inputs[0].shape().dims(), [1, 64, 5]);
        assert_eq!(inputs[1].view().data().as_i64().unwrap(), &[3]);
        assert_eq!(inputs[2].shape().dims(), [1, 32]);
        assert_eq!(inputs[2].view().data().as_f32().unwrap(), hint.as_vector());
        Ok(vec![
            f32s(&[1, 1024, 2], (0..1024).flat_map(|_| [0.0, 1.0]).collect()),
            i64s(&[1], vec![1]),
        ])
    })
}

pub(super) fn encoded(outputs: Vec<Tensor>, grid: &V4FrameGrid) -> anyhow::Result<Encoded> {
    Encoded::from_profile_outputs(outputs, grid, 768)
}

pub(super) fn cached_predictor(
    calls: Arc<AtomicUsize>,
    emitted: i64,
    committed: [f32; 2],
    base: f32,
) -> impl RuntimeSession {
    MockSession(move |inputs: &[Tensor]| {
        let n = calls.fetch_add(1, Ordering::Relaxed);
        let label = if n == 0 { 1024 } else { emitted };
        let [h, c] = if n == 0 { [0., 0.] } else { committed };
        assert_eq!(inputs[0].view().data().as_i64().unwrap(), &[label]);
        assert_eq!(inputs[1].view().data().as_f32().unwrap()[0], h);
        assert_eq!(inputs[2].view().data().as_f32().unwrap()[0], c);
        Ok(predictor_outputs(base + n as f32))
    })
}

pub(super) fn blank_then_emission() -> impl RuntimeSession {
    let calls = AtomicUsize::new(0);
    MockSession(move |inputs: &[Tensor]| {
        let n = calls.fetch_add(1, Ordering::Relaxed);
        let prediction = inputs[1].view().data().as_f32().unwrap()[0];
        assert_eq!(prediction, if n < 2 { 0. } else { 1. });
        let mut labels = [1024; 8];
        if n == 1 {
            labels[1] = 17;
        }
        Ok(vec![logits(labels)])
    })
}
