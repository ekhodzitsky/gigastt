use super::*;
use crate::runtime::factory::Runtime;

fn cpu_runtime() -> CandleRuntime {
    CandleRuntime::new(CandleDevice::Cpu).expect("CPU device always available")
}

#[test]
fn test_load_session_missing_candle_dir_is_load_failed() {
    let tmp = tempfile::tempdir().unwrap();
    // No `candle/` subdir exists; the encoder weights resolution must fail
    // with LoadFailed (not InferenceFailed) so it's classified consistently
    // with the ort encoder load path. (`Box<dyn RuntimeSession>` is not Debug,
    // so match on the Result rather than using expect_err.)
    let model_path = tmp.path().join("v3_rnnt_encoder.onnx");
    match cpu_runtime().load_session(&model_path, true) {
        Ok(_) => panic!("missing weights must fail"),
        Err(RuntimeError::LoadFailed { .. }) => {}
        Err(other) => panic!("expected LoadFailed, got {other:?}"),
    }
}

#[test]
fn test_load_session_bogus_filename_is_classification_error() {
    let tmp = tempfile::tempdir().unwrap();
    // A non-encoder file whose name is neither decoder nor joint/joiner must
    // hit the classification error branch.
    let model_path = tmp.path().join("something_else.onnx");
    match cpu_runtime().load_session(&model_path, false) {
        Ok(_) => panic!("unclassifiable file must fail"),
        Err(RuntimeError::InferenceFailed(msg)) => {
            assert!(
                msg.contains("cannot classify"),
                "expected classification error, got: {msg}"
            );
        }
        Err(other) => {
            panic!("expected InferenceFailed classification error, got {other:?}")
        }
    }
}
#[test]
fn test_candle_classification_preserves_explicit_encoder_and_alias_priority() {
    for (file, encoder, expected) in [
        ("decoder.onnx", true, "candle/encoder.safetensors"),
        ("DECODER-JOINT.onnx", false, "candle/decoder.safetensors"),
        ("joint.onnx", false, "candle/joiner.safetensors"),
        ("JOINER.onnx", false, "candle/joiner.safetensors"),
    ] {
        let role = Role::from_path(std::path::Path::new(file), encoder).unwrap();
        assert_eq!(role.relative_path(), expected);
    }
}
