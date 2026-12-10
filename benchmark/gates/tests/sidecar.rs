//! Verify statistical units, nullable waits, worker populations and saved JSON.
use gigastt_benchmark_gates::sidecar::{Raw, distribution, summarize};
use serde_json::{Value, json};
use std::{fs, process::Command};

fn raw() -> Value {
    json!({
        "case":"speaker", "pool":1, "observations":[
            {"stage":"speaker_embedding_total","wait_ns":null,"execution_ns":2_000_000}
        ],
        "rows":[{"kind":"batch","latency_ns":3_000_000,"checkout_ns":1_000_000,"rss_kib":1024}],
        "elapsed_ns":1_000_000_000,"process_cpu_ticks":250,"audio_seconds":2,
        "after_load_rss_kib":512,"load_ns":1,"cold_batch":{"latency_ns":1},
        "cold_interactive":{"latency_ns":1}
    })
}

#[test]
fn test_nearest_rank_percentiles_and_units() {
    let times: Vec<u64> = (1..=20).map(|i| i * 1_000_000).collect();
    let stats = distribution(&times);
    assert_eq!(stats.n, 20);
    assert_eq!(stats.p50_ms, Some(10.5));
    assert_eq!(stats.p95_ms, Some(19.0));
    assert_eq!(stats.sum_seconds, 0.21);
    let empty = distribution(&[]);
    assert_eq!(empty.n, 0);
    assert_eq!(empty.p50_ms, None);
    assert_eq!(empty.p95_ms, None);
    assert_eq!(empty.sum_seconds, 0.0);
}

#[test]
fn test_opaque_speaker_wait_and_recorded_cpu_units() {
    let decoded: Raw = serde_json::from_value(raw()).unwrap();
    let result = serde_json::to_value(summarize(&decoded, 250).unwrap()).unwrap();
    assert_eq!(result["cpu_seconds"], 1.0);
    assert_eq!(result["stages"]["speaker_embedding_total"]["wait"]["n"], 0);
    assert_eq!(
        result["stages"]["speaker_embedding_total"]["wait"]["p50_ms"],
        Value::Null
    );
    assert_eq!(
        result["stages"]["speaker_embedding_total"]["execution"]["p50_ms"],
        2.0
    );
    assert_eq!(result["peak_sampled_rss_mib"], 1.0);
    assert_eq!(result["audio_seconds_per_wall_second"], 2.0);
}

#[test]
fn test_interactive_only_metrics_are_separate() {
    let mut data = raw();
    data["rows"].as_array_mut().unwrap().push(json!({
        "kind":"interactive","latency_ns":4_000_000,"checkout_ns":2_000_000,
        "rss_kib":2048,"first_partial_ns":null,"stop_flush_ns":1_000_000,
        "chunk_ns":[1_000_000,3_000_000]
    }));
    let decoded: Raw = serde_json::from_value(data).unwrap();
    let result = serde_json::to_value(summarize(&decoded, 250).unwrap()).unwrap();
    assert_eq!(result["workers"]["interactive"]["first_partial"]["n"], 0);
    assert_eq!(result["workers"]["interactive"]["chunk"]["p50_ms"], 2.0);
    assert_eq!(
        result["workers"]["interactive"]["stop_flush"]["p95_ms"],
        1.0
    );
    assert!(result["workers"]["batch"].get("chunk").is_none());
    assert_eq!(result["requests_per_second"], 2.0);
    assert_eq!(result["peak_sampled_rss_mib"], 2.0);
}

#[test]
fn test_missing_samples_or_tick_rate_fail_closed() {
    let decoded: Raw = serde_json::from_value(raw()).unwrap();
    assert!(summarize(&decoded, 0).is_err());
    let mut data = raw();
    data["rows"] = json!([]);
    let decoded: Raw = serde_json::from_value(data).unwrap();
    assert!(summarize(&decoded, 250).is_err());
}

#[test]
fn test_summarize_cli_reads_only_expected_files_and_preserves_summary() {
    let temp = tempfile::tempdir().unwrap();
    fs::write(
        temp.path().join("provenance.json"),
        json!({"cpu_ticks_per_second":250}).to_string(),
    )
    .unwrap();
    for name in ["speaker-p1.json", "batch-p4.json"] {
        fs::write(temp.path().join(name), raw().to_string()).unwrap();
    }
    fs::write(temp.path().join("ignored-p3.json"), "not json").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sidecar-contention"))
        .args(["--output"])
        .arg(temp.path())
        .arg("--summarize-only")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: Value = serde_json::from_slice(&output.stdout).unwrap();
    let on_disk: Value =
        serde_json::from_slice(&fs::read(temp.path().join("summary.json")).unwrap()).unwrap();
    assert_eq!(actual, on_disk);
    assert_eq!(actual.as_object().unwrap().len(), 2);
    let decoded: Raw = serde_json::from_value(raw()).unwrap();
    let expected = serde_json::to_value(summarize(&decoded, 250).unwrap()).unwrap();
    assert_eq!(actual["speaker-p1"], expected);
    assert_eq!(actual["batch-p4"], expected);
}
