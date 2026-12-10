//! Immutable resource and phase timing receipts.
use crate::{
    resources::{MIN_FREE, SESSION_TIMEOUT, validate_phase_timing, validate_resources},
    write_json,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn lines(path: &Path, rows: &[Value]) {
    let text = rows
        .iter()
        .map(|row| format!("{row}\n"))
        .collect::<String>();
    fs::write(path, text).unwrap();
}

#[test]
fn test_exact_resource_samples_errors_and_summary() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let rows = [
        json!({"seconds":1,"free":MIN_FREE+1,"target_bytes":3}),
        json!({"seconds":2,"free":MIN_FREE+2,"target_bytes":4}),
    ];
    let raw = root.join("resource-samples.jsonl");
    lines(&raw, &rows);
    let term = json!({"terminal_error":null,"final":rows[1],"max_sampled_target_bytes":4,
        "min_sampled_free":MIN_FREE+1,"max_sampled_gap_seconds":1});
    let path = root.join("terminal-resource.json");
    write_json(&path, &term).unwrap();
    assert_eq!(validate_resources(root).unwrap(), 2.0);
    let mut altered = term.clone();
    altered["max_sampled_target_bytes"] = json!(5);
    write_json(&path, &altered).unwrap();
    assert!(validate_resources(root).is_err());
    write_json(&path, &term).unwrap();
    lines(&raw, &[json!({"unexpected":1})]);
    assert!(validate_resources(root).is_err());
}

#[test]
fn test_phase_timing_strict_and_bounded() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let actual = json!({"child_session_seconds":50,"parent_raw_recompute_seconds":25});
    let path = root.join("phase-timing.json");
    write_json(&path, &actual).unwrap();
    assert_eq!(validate_phase_timing(root, 100.0).unwrap(), actual);
    for (key, value) in [
        ("child_session_seconds", json!(true)),
        ("child_session_seconds", json!(0)),
        ("child_session_seconds", json!(SESSION_TIMEOUT + 1.0)),
        ("parent_raw_recompute_seconds", json!(51)),
        ("unexpected", json!(1)),
    ] {
        let mut invalid = actual.clone();
        invalid[key] = value;
        write_json(&path, &invalid).unwrap();
        assert!(validate_phase_timing(root, 100.0).is_err());
    }
    write_json(&path, &json!({"child_session_seconds":50})).unwrap();
    assert!(validate_phase_timing(root, 100.0).is_err());
    fs::remove_file(path).unwrap();
    assert!(validate_phase_timing(root, 100.0).is_err());
}
