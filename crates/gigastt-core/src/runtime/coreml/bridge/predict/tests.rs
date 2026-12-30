use super::*;

#[test]
fn test_noncontiguous_prediction_preserves_padding_and_logical_order() {
    let shape = [1, 2, 3];
    let strides = [8, 1, 3];
    let samples = [1.5, -2.25, 3.0, 4.0, 5.0, 6.0];
    let mut storage = [f16::from_f32(-1.0); 8];
    write_strided(storage.as_mut_ptr(), &samples, &shape, &strides);
    let logical = read_strided_f16(storage.as_ptr(), &shape, &strides);
    assert_eq!(logical, samples);
    let floats = storage.map(f16::to_f32);
    assert_eq!(floats, [1.5, 4.0, -1.0, -2.25, 5.0, -1.0, 3.0, 6.0]);
    assert_eq!(read_strided_f32(floats.as_ptr(), &shape, &strides), samples);
}
