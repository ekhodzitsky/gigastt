//! Model release comparison must match the current runtime pin.

use gigastt_check_tools::model_baseline;
use serde_json::json;

#[test]
fn test_release_must_compare_with_current_runtime_download() {
    let source =
        "pub(super) const PREQUANT_RELEASE_BASE: &str =\n    \"https://example.com/current\";";
    model_baseline::check(
        &json!({"baseline_release":"https://example.com/current"}),
        source,
    )
    .unwrap();
    assert!(
        model_baseline::check(
            &json!({"baseline_release":"https://example.com/older"}),
            source
        )
        .is_err()
    );
}

#[test]
fn test_missing_runtime_pin_fails_closed() {
    assert!(
        model_baseline::check(
            &json!({"baseline_release":"https://example.com/current"}),
            ""
        )
        .is_err()
    );
}
