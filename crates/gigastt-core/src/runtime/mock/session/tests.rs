use super::*;
use crate::runtime::tensor::TensorData;

fn scalar(value: f32) -> Tensor {
    Tensor::new(Shape::new(vec![1]), TensorData::F32(vec![value])).unwrap()
}

fn recorded_session() -> MockSession {
    MockSession::new(vec![Shape::new(vec![1, 2])], vec![scalar(42.0)])
}

#[test]
fn test_mock_session_returns_recorded_outputs() {
    let session = recorded_session();
    let input = Tensor::new(Shape::new(vec![1, 2]), TensorData::F32(vec![0.0, 0.0])).unwrap();
    let outputs = session.run(&[input]).unwrap();
    assert_eq!(outputs, [scalar(42.0)]);
    assert_eq!(session.call_count(), 1);
}

#[test]
fn test_mock_session_rejects_mismatched_shape() {
    let session = recorded_session();
    let input = Tensor::new(Shape::new(vec![1, 3]), TensorData::F32(vec![0.0; 3])).unwrap();
    let err = session.run(&[input]).unwrap_err();
    match err {
        RuntimeError::InvalidShape { expected, got } => {
            assert_eq!(expected.dims(), &[1, 2]);
            assert_eq!(got.dims(), &[1, 3]);
        }
        other => panic!("expected InvalidShape, got {other:?}"),
    }
}

#[test]
fn test_mock_session_rejects_wrong_input_count() {
    let session = MockSession::new(
        vec![Shape::new(vec![1]), Shape::new(vec![1])],
        vec![scalar(42.0)],
    );
    let input = scalar(0.0);
    let err = session.run(&[input]).unwrap_err();
    match err {
        RuntimeError::InvalidInputCount { expected, got } => {
            assert_eq!(expected, 2);
            assert_eq!(got, 1);
        }
        other => panic!("expected InvalidInputCount, got {other:?}"),
    }
}

#[test]
fn test_mock_runtime_loads_session_by_stem() {
    let mut sessions = HashMap::new();
    sessions.insert(
        "encoder".into(),
        Arc::new(MockSession::new(
            vec![Shape::new(vec![1])],
            vec![scalar(1.0)],
        )),
    );
    let runtime = MockRuntime { sessions };
    let session = runtime
        .load_session(Path::new("/models/encoder.onnx"), true)
        .expect("load by stem");
    let input = scalar(0.0);
    let outputs = session.run(&[input]).unwrap();
    assert_eq!(outputs, [scalar(1.0)]);
}

#[test]
fn test_mock_session_unconstrained_accepts_any_input_shape() {
    let session = MockSession::unconstrained(vec![scalar(7.0)]);
    let input = Tensor::new(Shape::new(vec![1, 64, 9]), TensorData::F32(vec![0.0; 576])).unwrap();
    let outputs = session.run(&[input]).unwrap();
    assert_eq!(outputs[0].view().data().as_f32().unwrap()[0], 7.0);
    assert_eq!(session.call_count(), 1);
}

#[test]
fn test_mock_runtime_missing_session_fails() {
    let runtime = MockRuntime {
        sessions: HashMap::new(),
    };
    let result = runtime.load_session(Path::new("/models/missing.onnx"), false);
    let err = match result {
        Ok(_) => panic!("expected load to fail"),
        Err(e) => e,
    };
    match err {
        RuntimeError::LoadFailed { message, .. } => {
            assert!(message.contains("no mock for missing"));
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
}
