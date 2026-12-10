use gigastt_quality_tools::quality::compare;
use serde_json::{Value, json};

fn report() -> Value {
    let sample = json!({"wall_seconds":1.0,"peak_rss_kib":100,"reference_words":20,
        "edits":2,"deletion_runs":0,"words_in_deletion_runs":0});
    let cases: Vec<_> = (0..7)
        .map(|i| {
            json!({"id":i.to_string(),
        "baseline":[sample.clone(),sample.clone(),sample.clone()],
        "candidate":[sample.clone(),sample.clone(),sample.clone()]})
        })
        .collect();
    json!({"schema":1,"cases":cases,"models":{"baseline":{"encoder_bytes":1000},"candidate":{"encoder_bytes":1000}}})
}

fn release() -> Value {
    json!({"resource_transition":{
        "encoder_pairs":{"rnnt":{"baseline":"a".repeat(64),"candidate":"b".repeat(64)}},
        "max_encoder_ratio":1.45,"max_peak_rss_ratio":1.5,
    }})
}

#[test]
fn test_identical_metrics_pass() {
    assert!(compare(&report(), &release()).unwrap().is_empty());
}

#[test]
fn test_each_regression_fails() {
    for (key, value) in [
        ("wall_seconds", 2),
        ("peak_rss_kib", 200),
        ("edits", 3),
        ("deletion_runs", 1),
        ("words_in_deletion_runs", 3),
    ] {
        let mut r = report();
        r["cases"][0]["candidate"][1][key] = json!(value);
        assert!(!compare(&r, &release()).unwrap().is_empty(), "{key}");
    }
    let mut r = report();
    r["models"]["candidate"]["encoder_bytes"] = json!(1200);
    assert!(!compare(&r, &release()).unwrap().is_empty());
}

#[test]
fn test_memory_exception_is_bound_to_exact_reviewed_models() {
    let mut r = report();
    let mut rel = release();
    r["head"] = json!("rnnt");
    r["models"]["baseline"]["files"]["v3_rnnt_encoder_int8.onnx"] = json!("a".repeat(64));
    r["models"]["candidate"]["files"]["v3_rnnt_encoder_int8.onnx"] = json!("b".repeat(64));
    r["models"]["candidate"]["encoder_bytes"] = json!(1400);
    for case in r["cases"].as_array_mut().unwrap() {
        for sample in case["candidate"].as_array_mut().unwrap() {
            sample["peak_rss_kib"] = json!(140);
        }
    }
    assert!(compare(&r, &rel).unwrap().is_empty());
    r["models"]["candidate"]["files"]["v3_rnnt_encoder_int8.onnx"] = json!("c".repeat(64));
    assert!(!compare(&r, &rel).unwrap().is_empty());
    rel["heads"]["rnnt"]["candidate_encoder_sha256"] = json!("c".repeat(64));
    assert!(!compare(&r, &rel).unwrap().is_empty());
}

#[test]
fn test_incomplete_or_invalid_evidence_fails() {
    for mutation in 0..5 {
        let mut r = report();
        match mutation {
            0 => {
                r["cases"].as_array_mut().unwrap().pop();
            }
            1 => {
                r["cases"][0]["candidate"].as_array_mut().unwrap().pop();
            }
            2 => r["cases"][0]["candidate"][0]["wall_seconds"] = Value::Null,
            3 => r["cases"][0]["candidate"][0]["edits"] = json!(-1),
            _ => r["cases"][1]["id"] = json!("0"),
        }
        assert!(compare(&r, &release()).is_err(), "{mutation}");
    }
}
