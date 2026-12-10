//! Required gate fails on any lost round, quality/hash, cache or limit error.
use gigastt_objc_tools::{
    gate::{affected_inputs, validate},
    require_model_host,
};
use serde_json::{Value, json};

fn report() -> Value {
    let mode = json!({"seconds":1.0,"load_seconds":0.5,"cached":true,
        "outputs":vec![json!({"sha256":"a".repeat(64),"shape":[1,1024,192]});3]});
    let row = json!({"peak_rss_bytes":1000,"fixtures":vec!["b".repeat(64);3],
        "modes":{"cpu":mode,"cpu_and_ne":mode}});
    json!({"base":vec![row.clone();7],"candidate":vec![row;7]})
}

#[test]
fn test_identical_required_measurements_pass() {
    let summary = validate(&report()).unwrap();
    assert_eq!(summary.as_object().unwrap().len(), 5);
    assert!(
        summary
            .as_object()
            .unwrap()
            .values()
            .all(|metric| metric["median_ratio"] == 1.0)
    );
}

#[test]
fn test_missing_changed_output_and_fixture_or_cache_fail_closed() {
    let mut invalid = report();
    invalid["candidate"].as_array_mut().unwrap().pop();
    assert!(validate(&invalid).is_err());
    let mut invalid = report();
    invalid["candidate"][2]["modes"]["cpu"]["outputs"][0]["sha256"] = json!("c".repeat(64));
    assert!(validate(&invalid).is_err());
    let mut invalid = report();
    invalid["candidate"][0]["fixtures"][0] = json!("c".repeat(64));
    assert!(validate(&invalid).is_err());
    let mut invalid = report();
    invalid["candidate"][0]["modes"]["cpu"]["cached"] = json!(false);
    assert!(validate(&invalid).is_err());
}

#[test]
fn test_invalid_metrics_shape_and_hash_fail() {
    for value in [json!(0), json!(-1), Value::Null, json!(true)] {
        let mut invalid = report();
        invalid["candidate"][0]["modes"]["cpu"]["seconds"] = value;
        assert!(validate(&invalid).is_err());
    }
    let mut invalid = report();
    for row in invalid["base"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .chain(std::iter::empty())
    {
        row["modes"]["cpu"]["outputs"][0]["shape"] = json!([0]);
    }
    assert!(validate(&invalid).is_err());
}

#[test]
fn test_timing_and_rss_limits_exact() {
    for (key, value) in [("seconds", 1.05), ("load_seconds", 0.525)] {
        let mut boundary = report();
        for row in boundary["candidate"].as_array_mut().unwrap() {
            row["modes"]["cpu"][key] = json!(value);
        }
        validate(&boundary).unwrap();
        for row in boundary["candidate"].as_array_mut().unwrap() {
            row["modes"]["cpu"][key] = json!(value + 0.000001);
        }
        assert!(validate(&boundary).is_err());
    }
    let mut memory = report();
    for row in memory["candidate"].as_array_mut().unwrap() {
        row["peak_rss_bytes"] = json!(1100);
    }
    validate(&memory).unwrap();
    memory["candidate"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .for_each(|row| row["peak_rss_bytes"] = json!(1101));
    assert!(validate(&memory).is_err());
}

fn lock(source: &str, checksum: &str) -> String {
    format!(
        "[[package]]\nname=\"objc2\"\nversion=\"0.6.5\"\nsource=\"{source}\"\nchecksum=\"{checksum}\"\n"
    )
}

#[test]
fn test_objective_c_source_checksum_and_bridge_changes_trigger_gate() {
    let current = lock("registry+same", "first");
    assert!(!affected_inputs(&current, &current, "").unwrap());
    assert!(
        affected_inputs(
            &lock("git+repo#old", "first"),
            &lock("git+repo#new", "first"),
            ""
        )
        .unwrap()
    );
    assert!(affected_inputs(&current, &lock("registry+same", "second"), "").unwrap());
    assert!(
        affected_inputs(
            &current,
            &current,
            "crates/gigastt-core/src/runtime/coreml/bridge/predict.rs"
        )
        .unwrap()
    );
    assert!(
        !affected_inputs(
            &current,
            &current,
            "crates/gigastt-core/src/runtime/coreml/bridge/tests/objc_lifetime.rs"
        )
        .unwrap()
    );
}

#[test]
fn test_macos_15_or_newer_required() {
    for version in ["14.8.9", "", "unknown", "15.", "15.7.x"] {
        assert!(require_model_host(version).is_err());
    }
    for version in ["15", "15.0", "15.7.1", "26.0"] {
        require_model_host(version).unwrap();
    }
}
