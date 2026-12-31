use super::*;
use crate::runtime::tensor::{Shape, TensorData};

struct LegacySession(Vec<Tensor>);
impl RuntimeSession for LegacySession {
    fn run(&self, _: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        Ok(self.0.clone())
    }
}

#[test]
fn test_f32_workspace_default_preserves_capacity_and_validates_before_write() {
    let float = Tensor::new(Shape::new(vec![2]), TensorData::F32(vec![1.0, 2.0])).unwrap();
    let integer = Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![3])).unwrap();
    let mut first = vec![9.0; 4];
    let mut second = vec![8.0; 4];
    let pointer = first.as_ptr();
    LegacySession(vec![float.clone()])
        .run_f32_into(&[], &mut [&mut first])
        .unwrap();
    assert_eq!(first, [1.0, 2.0]);
    assert_eq!(first.as_ptr(), pointer);
    let original = first.clone();
    let error = LegacySession(vec![float.clone()])
        .run_f32_into(&[], &mut [&mut first, &mut second])
        .unwrap_err();
    assert!(matches!(error, RuntimeError::InferenceFailed(message)
        if message == "expected 1 output buffers, got 2"));
    assert_eq!(first, original);
    assert_eq!(second, [8.0; 4]);
    assert!(matches!(
        LegacySession(vec![float, integer]).run_f32_into(&[], &mut [&mut first, &mut second]),
        Err(RuntimeError::UnsupportedElementType(_))
    ));
    assert_eq!(first, original);
    assert_eq!(second, [8.0; 4]);
    LegacySession(vec![]).run_f32_into(&[], &mut []).unwrap();
}
