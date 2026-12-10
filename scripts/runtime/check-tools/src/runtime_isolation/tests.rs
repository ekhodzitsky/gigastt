//! Exercise the same exemptions and backend boundaries as the previous gate.
use super::*;

fn findings() -> Findings {
    Findings {
        ort: vec![],
        candle: vec![],
        objc2: vec![],
    }
}

#[test]
fn production_leaks_and_test_exemptions() {
    let mut result = findings();
    let patterns = Patterns::new().unwrap();
    let production = Path::new("crates/core/src/engine.rs");
    inspect(
        production,
        "use ort::Session;\nuse candle_core::Tensor;\nuse objc2_foundation::NSObject;",
        &patterns,
        &mut result,
    );
    assert_eq!(result.ort.len(), 1);
    assert_eq!(result.candle.len(), 1);
    assert_eq!(result.objc2.len(), 1);
    let before = result.ort.len();
    inspect(
        production,
        "#[cfg(test)]\nmod tests {\nuse ort::Session;\n}\n",
        &patterns,
        &mut result,
    );
    inspect(
        Path::new("crates/core/src/engine_tests.rs"),
        "use ort::Session;",
        &patterns,
        &mut result,
    );
    assert_eq!(result.ort.len(), before);
}

#[test]
fn backend_specific_adapters_keep_their_dependencies() {
    let mut result = findings();
    let patterns = Patterns::new().unwrap();
    for (path, code) in [
        (
            "crates/core/src/runtime/ort/session.rs",
            "use ort::Session;",
        ),
        (
            "crates/core/src/runtime/candle/session.rs",
            "use candle_core::Tensor;",
        ),
        (
            "crates/core/src/runtime/coreml/session.rs",
            "use objc2_core_ml::MLModel;",
        ),
    ] {
        inspect(Path::new(path), code, &patterns, &mut result);
    }
    assert!(result.ort.is_empty() && result.candle.is_empty() && result.objc2.is_empty());
}
