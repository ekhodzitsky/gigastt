use super::*;
use crate::model::ModelVariant;

// A directory containing more than one variant must respect the selected head.
fn assert_ort_fallback() {
    for variant in [
        Some(ModelVariant::E2eRnnt),
        Some(ModelVariant::MlCtc),
        Some(ModelVariant::MlCtcLarge),
        None,
    ] {
        assert_eq!(select_backend(variant), BackendKind::Ort, "{variant:?}");
    }
}

#[test]
fn select_backend_non_rnnt_and_none_are_always_ort() {
    assert_ort_fallback();
}

// On the default ort builds (cpu / coreml / cuda) even `Rnnt` uses the ort
// backend — the rnnt-only accelerated backends aren't compiled in.
#[cfg(not(any(feature = "candle", all(feature = "ane", target_os = "macos"))))]
#[test]
fn select_backend_rnnt_is_ort_without_accelerated_backend() {
    assert_eq!(select_backend(Some(ModelVariant::Rnnt)), BackendKind::Ort);
}

// `PrepackedWeights::new` calls `OrtGetApiBase`. Miri aborts on that
// foreign function instead of failing the test.
#[test]
#[cfg_attr(miri, ignore = "calls into onnxruntime FFI")]
fn test_cpu_factory_can_attach_prepacked_weights() {
    let pw = Arc::new(ort::session::builder::PrepackedWeights::new());
    let f = OrtFactory::cpu().with_prepacked_weights(pw);
    // create() must succeed without a model path (runtime shell only).
    let rt = f.create(1).expect("cpu runtime with prepacked");
    drop(rt);
}

// On a candle build, `Rnnt` picks the Candle backend but every other head (and
// `None`) still falls through to ort — proving the fix's `is_rnnt` gate.
#[cfg(feature = "candle")]
#[test]
fn select_backend_candle_only_for_rnnt() {
    assert_eq!(
        select_backend(Some(ModelVariant::Rnnt)),
        BackendKind::Candle
    );
    assert_ort_fallback();
}

// Same for the ANE (macOS) build.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[test]
fn select_backend_ane_only_for_rnnt() {
    assert_eq!(select_backend(Some(ModelVariant::Rnnt)), BackendKind::Ane);
    assert_ort_fallback();
}
