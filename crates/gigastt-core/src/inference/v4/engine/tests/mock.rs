use super::{LanguageHint, V4FrameGrid, decode};
use crate::runtime::{
    RuntimeError, RuntimeSession,
    tensor::{Shape, Tensor, TensorData},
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

pub(super) fn encoded(outputs: Vec<Tensor>, grid: &V4FrameGrid) -> anyhow::Result<decode::Encoded> {
    decode::Encoded::from_profile_outputs(outputs, grid, 768)
}
