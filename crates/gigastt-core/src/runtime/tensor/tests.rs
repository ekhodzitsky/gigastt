use super::*;

#[test]
fn test_tensor_shape_and_data_match() {
    let t = Tensor::new(Shape::new(vec![2, 3]), TensorData::F32(vec![0.0; 6])).unwrap();
    assert_eq!(t.shape().dims(), &[2, 3]);
    assert_eq!(t.element_type(), ElementType::F32);
}

#[test]
fn test_tensor_rejects_mismatched_data() {
    let err = Tensor::new(Shape::new(vec![2, 3]), TensorData::F32(vec![0.0; 5])).unwrap_err();
    assert!(matches!(
        err,
        crate::runtime::RuntimeError::DataLengthMismatch {
            expected: 6,
            got: 5
        }
    ));
}

#[test]
fn test_shape_elements() {
    assert_eq!(Shape::new(vec![2, 3, 4]).elements(), 24);
    assert_eq!(Shape::new(vec![]).elements(), 1);
}

#[test]
fn test_tensor_view_f32() {
    let t = Tensor::new(
        Shape::new(vec![2, 2]),
        TensorData::F32(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();
    let v = t.view();
    assert_eq!(v.shape().dims(), &[2, 2]);
    assert_eq!(v.data().as_f32(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
}

#[test]
fn test_tensor_view_non_f32_returns_none() {
    let t = Tensor::new(Shape::new(vec![2]), TensorData::I32(vec![1, 2])).unwrap();
    let v = t.view();
    assert_eq!(v.data().as_f32(), None);
}

#[test]
fn test_shape_elements_zero_dimension() {
    assert_eq!(Shape::new(vec![0]).elements(), 0);
    assert_eq!(Shape::new(vec![2, 0]).elements(), 0);
}

#[test]
#[should_panic(
    expected = "tensor data length mismatch: DataLengthMismatch { expected: 6, got: 5 }"
)]
fn test_new_checked_preserves_length_mismatch_contract() {
    Tensor::new_checked(Shape::new(vec![2, 3]), TensorData::F32(vec![0.0; 5]));
}
