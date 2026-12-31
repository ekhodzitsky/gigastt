use super::*;

#[test]
fn test_f32_roundtrip_preserves_shape_and_data() {
    let original = Tensor::new(
        Shape::new(vec![1, 2, 3]),
        TensorData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    .unwrap();

    check_roundtrip(&original, DType::F32);
}

#[test]
fn test_i64_to_candle_preserves_values() {
    let t = Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![123])).unwrap();
    let c = to_candle(&t, &Device::Cpu).unwrap();
    assert_eq!(c.dims(), &[1]);
    assert_eq!(
        c.flatten_all().unwrap().to_vec1::<i64>().unwrap(),
        vec![123]
    );
}

#[test]
fn test_i64_roundtrip_preserves_dtype_and_data() {
    let original = Tensor::new(Shape::new(vec![1, 3]), TensorData::I64(vec![1, 2, 3])).unwrap();

    check_roundtrip(&original, DType::I64);
}

fn check_roundtrip(original: &Tensor, dtype: DType) {
    let c = to_candle(original, &Device::Cpu).unwrap();
    assert_eq!(c.dims(), original.shape().dims());
    assert_eq!(c.dtype(), dtype);
    assert_eq!(&from_candle(&c).unwrap(), original);
}

#[test]
fn test_i32_widens_to_i64_without_losing_sign() {
    let values = [i32::MIN, -1, 0, i32::MAX];
    let input = Tensor::new(Shape::new(vec![2, 2]), TensorData::I32(values.to_vec())).unwrap();
    let t = to_candle(&input, &Device::Cpu).unwrap();
    assert_eq!(t.dtype(), DType::I64);
    let result = from_candle(&t).unwrap();
    assert_eq!(result.shape(), input.shape());
    assert_eq!(
        result.view().data().as_i64(),
        Some(&values.map(i64::from)[..])
    );
}
