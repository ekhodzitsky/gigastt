//! Exact model-free outputs compared to the original CPython gate and pilot.
use gigastt_objc_tools::{gate, pilot};
use serde_json::Value;

#[test]
fn test_nonuniform_gate_and_pilot_match_original_python_outputs() {
    let fixture: Value = serde_json::from_str(include_str!("python-golden.json")).unwrap();
    assert_eq!(
        gate::validate(&fixture["gate"]["report"]).unwrap(),
        fixture["gate"]["expected"]
    );
    assert_eq!(
        pilot::validate(&fixture["pilot"]["report"]).unwrap(),
        fixture["pilot"]["expected"]
    );
}
