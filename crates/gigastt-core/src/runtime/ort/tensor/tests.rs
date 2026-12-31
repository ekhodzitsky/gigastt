use super::*;

fn check_roundtrip(dims: Vec<usize>, data: TensorData) {
    let tensor = Tensor::new(Shape::new(dims), data).unwrap();
    let borrowed = tensor.as_ort_input().unwrap();
    assert!(matches!(borrowed, SessionInputValue::View(_)));
    let actual = match tensor.view().data() {
        TensorDataView::F32(_) => copy_tensor(&borrowed, TensorData::F32),
        TensorDataView::I32(_) => copy_tensor(&borrowed, TensorData::I32),
        TensorDataView::I64(_) => copy_tensor(&borrowed, TensorData::I64),
    };
    assert_eq!(actual.unwrap(), tensor);

    let value = tensor.clone().into_ort_value().unwrap();
    assert_eq!(value_to_tensor(value).unwrap(), tensor);
}

// Skipped under Miri: constructs a real `ort::value::Tensor`, which calls
// into the onnxruntime C API — a foreign function Miri cannot interpret.
#[test]
#[cfg_attr(miri, ignore = "calls into onnxruntime FFI")]
fn test_tensor_ort_roundtrip_f32() {
    check_roundtrip(
        vec![2, 3],
        TensorData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    );
}

#[test]
#[cfg_attr(miri, ignore = "calls into onnxruntime FFI")]
fn test_tensor_ort_roundtrip_i32() {
    check_roundtrip(vec![3], TensorData::I32(vec![1, 2, 3]));
}

#[test]
#[cfg_attr(miri, ignore = "calls into onnxruntime FFI")]
fn test_tensor_ort_roundtrip_i64() {
    check_roundtrip(vec![2, 2], TensorData::I64(vec![1, 2, 3, 4]));
}
