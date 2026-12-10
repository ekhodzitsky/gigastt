//! Seven-pair speaker protocol, quality, and metric regression tests.
use gigastt_performance_tools::speaker::check_speaker_revisions;
use serde_json::{Value, json};

fn report() -> Value {
    let sample = json!({"model_sha256":"a".repeat(64),"fixture_sha256": vec!["b".repeat(64);3],
        "pool_size":4,"logical_cpus":4,
        "load_seconds":0.2,"embedding_seconds":0.6,"offline_seconds":1.0,
        "streaming_seconds":1.0,"rss_kib":200000,"peak_rss_kib":210000,
        "embeddings":vec![vec![1.0;256];3],
        "offline_turns":[[0.0,1.0,0]],"streaming_turns":[[0.0,1.0,0]]});
    json!({"base":vec![sample.clone();7],"candidate":vec![sample;7]})
}

#[test]
fn test_matching_and_pairwise_median() {
    let mut report = report();
    let ratio = check_speaker_revisions(&report).unwrap();
    assert_eq!(
        serde_json::to_value(ratio).unwrap(),
        json!({
        "load_seconds":1.0,"embedding_seconds":1.0,"offline_seconds":1.0,
        "streaming_seconds":1.0,"rss_kib":1.0,"peak_rss_kib":1.0})
    );
    for i in 0..3 {
        report["candidate"][i]["load_seconds"] = json!(100.0);
    }
    assert_eq!(check_speaker_revisions(&report).unwrap().load_seconds, 1.0);
    report["candidate"][3]["load_seconds"] = json!(100.0);
    assert!(check_speaker_revisions(&report).is_err());
}

#[test]
fn test_each_metric_limits_unchanged() {
    for metric in [
        "embedding_seconds",
        "offline_seconds",
        "streaming_seconds",
        "load_seconds",
        "rss_kib",
        "peak_rss_kib",
    ] {
        let mut report = report();
        for sample in report["candidate"].as_array_mut().unwrap() {
            sample[metric] = json!(sample[metric].as_f64().unwrap() * 1.3);
        }
        assert!(check_speaker_revisions(&report).is_err(), "{metric}");
    }
}

#[test]
fn test_missing_or_invalid_measurements() {
    for metric in [
        "embedding_seconds",
        "load_seconds",
        "rss_kib",
        "peak_rss_kib",
    ] {
        for value in [json!(0), json!(-1), json!(true), Value::Null] {
            let mut report = report();
            report["candidate"][0][metric] = value;
            assert!(check_speaker_revisions(&report).is_err(), "{metric}");
        }
    }
    let mut report = report();
    report["candidate"].as_array_mut().unwrap().pop();
    assert!(check_speaker_revisions(&report).is_err());
}

#[test]
fn test_quality_and_protocol_changes_fail() {
    for (metric, value) in [
        ("model_sha256", json!("c".repeat(64))),
        ("fixture_sha256", json!([])),
        ("pool_size", json!(1)),
        ("logical_cpus", json!(2)),
        ("embeddings", json!([])),
        ("offline_turns", json!([])),
        ("streaming_turns", json!([[0.0, 1.0, 1]])),
    ] {
        let mut report = report();
        report["candidate"][0][metric] = value;
        assert!(check_speaker_revisions(&report).is_err(), "{metric}");
    }
    let mut report = report();
    report["candidate"][0]["embeddings"][0][0] = json!(1.01);
    assert!(check_speaker_revisions(&report).is_err());
}

#[test]
fn test_python_equivalent_decimal_roundtrip_near_threshold() {
    // Exact decimal roundtrip matters at strict ratio boundaries.
    let mut report = report();
    for row in report["candidate"].as_array_mut().unwrap() {
        row["load_seconds"] = json!(0.21);
    }
    let serialized = serde_json::to_vec(&report).unwrap();
    let parsed = serde_json::from_slice(&serialized).unwrap();
    assert_eq!(
        check_speaker_revisions(&parsed).unwrap().load_seconds,
        0.21 / 0.2
    );
}
