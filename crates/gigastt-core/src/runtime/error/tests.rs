use super::*;

#[test]
fn test_original_runtime_error_exhaustive_match_remains_compatible() {
    fn category(error: RuntimeError) -> &'static str {
        match error {
            RuntimeError::LoadFailed { .. } => "load",
            RuntimeError::InferenceFailed(_) => "inference",
            RuntimeError::InvalidShape { .. } => "shape",
            RuntimeError::UnsupportedElementType(_) => "type",
            RuntimeError::InvalidInputCount { .. } => "inputs",
            RuntimeError::DataLengthMismatch { .. } => "length",
        }
    }
    assert_eq!(
        category(RuntimeError::InferenceFailed("test".into())),
        "inference"
    );
}

#[test]
fn test_load_failed_display() {
    let e = RuntimeError::LoadFailed {
        path: PathBuf::from("encoder.onnx"),
        message: "not found".into(),
    };
    assert!(
        !e.to_string().contains("encoder.onnx"),
        "display must not leak the model path"
    );
    assert_eq!(e.to_string(), "failed to load model: not found");
}

#[test]
fn test_invalid_shape_display() {
    let message = RuntimeError::InvalidShape {
        expected: Shape::new(vec![2, 3]),
        got: Shape::new(vec![3, 2]),
    }
    .to_string();
    assert!(message.contains("invalid tensor shape"));
    assert!(message.contains("[2, 3]"));
    assert!(message.contains("[3, 2]"));
}

#[test]
fn test_inference_failed_display() {
    let e = RuntimeError::InferenceFailed("session is closed".into());
    assert_eq!(e.to_string(), "inference failed: session is closed");
}

#[test]
fn test_invalid_input_count_display() {
    let e = RuntimeError::InvalidInputCount {
        expected: 3,
        got: 2,
    };
    assert_eq!(e.to_string(), "invalid input count: expected 3, got 2");
}

#[test]
fn test_unsupported_element_type_display() {
    let e = RuntimeError::UnsupportedElementType(ElementType::I64);
    assert_eq!(e.to_string(), "unsupported element type: I64");
}
