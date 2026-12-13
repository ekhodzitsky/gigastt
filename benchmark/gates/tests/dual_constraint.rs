//! Regression cases for every competing quality, resource and latency constraint.
use gigastt_benchmark_gates::dual_constraint::{compare, pass_note, stretch_note};
use serde_json::{Value, json};
use std::{path::Path, process::Command};

fn freeze() -> Value {
    json!({
        "schema": "t",
        "protocol": {"batches": 3, "rss_sample_point": "after_short_fixtures_before_long", "pool_size": 1, "model_variant": "rnnt"},
        "metrics": {
            "fixture_texts": ["a", "b"],
            "warm_rtf_long40_best": 0.0296,
            "warm_rtf_long40_mean": 0.031,
            "warm_rtf_short_fixtures_mean": 0.0343,
            "rss_mb_after_decode_pool1": 283.0,
            "rss_mb_after_ready_pool1": 266.0,
            "resident_mb_pool1_footprint": 54.0,
            "cold_start_sec_pool1": 1.2,
            "competitive_bar_rtf": 0.03,
            "stretch_rtf_lo": 0.015,
            "stretch_rtf_hi": 0.020
        }
    })
}

fn post() -> Value {
    let mut post = freeze();
    post["metrics"]["warm_rtf_long40_best"] = json!(0.028);
    post["metrics"]["warm_rtf_long40_mean"] = json!(0.0305);
    post["metrics"]["warm_rtf_short_fixtures_mean"] = json!(0.033);
    post["metrics"]["rss_mb_after_decode_pool1"] = json!(280.0);
    post["metrics"]["rss_mb_after_ready_pool1"] = json!(265.0);
    post["metrics"]["resident_mb_pool1_footprint"] = json!(53.0);
    post["metrics"]["cold_start_sec_pool1"] = json!(1.1);
    post
}

#[test]
fn test_pass_strict_improvement_quality_and_ram() {
    assert!(compare(&freeze(), &post()).unwrap().is_empty());
}

fn check_failure(key: &str, value: Value, reason: &str) {
    let mut candidate = post();
    candidate["metrics"][key] = value;
    let failures = compare(&freeze(), &candidate).unwrap();
    assert!(
        failures.iter().any(|failure| failure.contains(reason)),
        "{key}: {failures:?}"
    );
}

#[test]
fn test_quality_and_primary_rtf_fail_independently() {
    for (key, value, reason) in [
        (
            "fixture_texts",
            json!(["goodbye", "b"]),
            "quality: fixture[0]",
        ),
        ("fixture_texts", json!(["a"]), "fixture count mismatch"),
        ("fixture_texts", Value::Null, "missing fixture_texts"),
        ("warm_rtf_long40_mean", json!(0.034), "MEAN regressed"),
        (
            "warm_rtf_long40_best",
            json!(0.0296),
            "not strictly improved",
        ),
        (
            "warm_rtf_long40_best",
            Value::Null,
            "missing warm_rtf_long40_best",
        ),
    ] {
        check_failure(key, value, reason);
    }
}

#[test]
fn test_ram_cold_start_and_short_mean_fail_independently() {
    for (key, value, reason) in [
        (
            "rss_mb_after_decode_pool1",
            json!(300.0),
            "RSS@decode pool1",
        ),
        ("rss_mb_after_ready_pool1", json!(300.0), "RSS@ready pool1"),
        (
            "resident_mb_pool1_footprint",
            json!(70.0),
            "resident footprint pool1",
        ),
        ("cold_start_sec_pool1", json!(2.0), "cold-start"),
        (
            "warm_rtf_short_fixtures_mean",
            json!(0.05),
            "short-fixture mean",
        ),
    ] {
        check_failure(key, value, reason);
    }
}

#[test]
fn test_absolute_competitive_bar_even_on_slower_host() {
    let mut f = freeze();
    f["metrics"]["warm_rtf_long40_best"] = json!(0.0474);
    f["metrics"]["warm_rtf_long40_mean"] = json!(0.049);
    let mut p = post();
    p["metrics"]["warm_rtf_long40_best"] = json!(0.0423);
    p["metrics"]["warm_rtf_long40_mean"] = json!(0.0468);
    assert_eq!(
        compare(&f, &p).unwrap(),
        ["rtf: competitive bar missed (0.0423 > 0.03)"]
    );
}

#[test]
fn test_protocol_fields_and_missing_optional_measurements() {
    for key in ["batches", "rss_sample_point", "pool_size", "model_variant"] {
        let mut candidate = post();
        candidate["protocol"][key] = json!("different");
        assert!(
            compare(&freeze(), &candidate)
                .unwrap()
                .iter()
                .any(|failure| failure.contains(&format!("protocol: {key} mismatch")))
        );
    }
    let f = json!({"warm_rtf_long40_best": "0.0296", "competitive_bar_rtf": 0});
    let p = json!({"warm_rtf_long40_best": 0.028});
    assert!(compare(&f, &p).unwrap().is_empty());
    assert_eq!(
        pass_note(&p).unwrap(),
        "PASS dual-constraint gate: long40 BEST=0.028 MEAN=None RSS@decode=None quality=ok competitive_absolute"
    );
}

#[test]
fn test_nonfinite_measurements_fail_closed() {
    let mut p = post();
    p["metrics"]["warm_rtf_long40_best"] = json!("NaN");
    assert!(compare(&freeze(), &p).is_err());
}

#[test]
fn test_stretch_is_aspirational_and_missing_report_supported() {
    let p = json!({"warm_rtf_long40_best": 0.017});
    assert!(
        stretch_note(&freeze(), &p)
            .unwrap()
            .starts_with("stretch: met")
    );
    assert_eq!(
        stretch_note(&freeze(), &json!({})).unwrap(),
        "stretch: no post RTF"
    );
}

#[test]
fn test_archived_cli_exact_output() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../results_dual_constraint");
    let temp = tempfile::tempdir().unwrap();
    let note = temp.path().join("stretch-note.txt");
    let output = Command::new(env!("CARGO_BIN_EXE_dual-constraint-gate"))
        .args(["--freeze"])
        .arg(root.join("freeze.json"))
        .args(["--post"])
        .arg(root.join("post.json"))
        .args(["--stretch-note"])
        .arg(&note)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stretch = "stretch: open — post long40 BEST=0.0288 vs target [0.015, 0.02]; no axis was regressed to chase stretch (dual-constraint holds). competitive: met (post BEST 0.0288 ≤ 0.03)";
    assert_eq!(
        stdout,
        format!(
            "{stretch}\nPASS dual-constraint gate: long40 BEST=0.0288 MEAN=0.0289 RSS@decode=284.0 quality=ok competitive_absolute\n"
        )
    );
    assert_eq!(
        std::fs::read_to_string(note).unwrap(),
        format!("{stretch}\n")
    );
}
