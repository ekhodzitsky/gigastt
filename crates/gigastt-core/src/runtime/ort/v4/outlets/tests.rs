use super::*;

#[test]
fn test_full_context_only_encoder_output_can_leave_width_symbolic() {
    use TensorAxis::{Batch, Fixed, Frames};
    let encoded = TensorSpec {
        name: "encoded",
        element: TensorElement::F32,
        axes: &[Batch, Fixed(768), Frames],
    };
    assert_eq!(validate_full_shape(&[-1, 768, -1], &encoded, false), Ok(()));
    assert_eq!(validate_full_shape(&[-1, -1, -1], &encoded, true), Ok(()));
    assert_eq!(
        validate_full_shape(&[-1, -1, -1], &encoded, false),
        Err("unexpected v4 graph dimension encoded[1]=-1".into())
    );
    for shape in [[-1, 1024, -1], [1, 768, -1], [-1, 768, 8]] {
        assert!(validate_full_shape(&shape, &encoded, true).is_err());
    }
    let other = TensorSpec {
        name: "other",
        ..encoded
    };
    assert!(validate_full_shape(&[-1, -1, -1], &other, true).is_err());
}

#[test]
fn test_streaming_output_specialization_respects_profile_and_time() {
    let encoded = StreamingTensorSpec {
        name: "encoded",
        element: TensorElement::F32,
        shape: &[-1, -1, -1],
    };
    let matches = |shape: &[i64], geometry| streaming_shape_matches(shape, &encoded, geometry);
    assert!(matches(&[-1, -1, -1], None));
    assert!(!matches(&[1, 768, -1], None));
    assert!(!matches(&[1, 768, -1], Some(OutputProfile::Vad)));
    assert!(matches(&[1, 768, -1], Some(OutputProfile::V4)));
    assert!(!matches(&[1, 768, 8], Some(OutputProfile::V4)));
    assert!(!matches(&[1, 768, -1], Some(OutputProfile::Multilingual)));
    assert!(matches(&[1, 1024, -1], Some(OutputProfile::Multilingual)));
    let cache = StreamingTensorSpec {
        name: "next_cache_0",
        shape: &[1, -1, 768],
        ..encoded
    };
    assert!(streaming_shape_matches(
        &[1, 32, 768],
        &cache,
        Some(OutputProfile::V4)
    ));
    assert!(!streaming_shape_matches(&[1, 32, 768], &cache, None));
}
