//! A single head is useful only with an explicit, matching selection.
mod common;

use common::{config, reviewed_report};
use gigastt_asr_tools::{HEADS, SIDES, quality};
use serde_json::{Value, json};
use std::{fs, process::Command};

fn shard(head: &str) -> Value {
    let mut report = reviewed_report(&config());
    report["heads"]
        .as_object_mut()
        .unwrap()
        .retain(|key, _| key == head);
    report["selected_head"] = json!(head);
    report
}

fn verify(report: &Value, options: &[&str]) -> std::process::Output {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("report.json");
    fs::write(&path, report.to_string()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_asr-performance"))
        .arg("--check")
        .arg(path)
        .args(options)
        .output()
        .unwrap()
}

#[test]
fn test_check_requires_explicit_matching_head_and_all_ratios() {
    for head in HEADS {
        let report = shard(head);
        assert!(!verify(&report, &[]).status.success());
        let output = verify(&report, &["--head", head]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let checked: Value = serde_json::from_slice(&output.stdout).unwrap();
        let ratios = checked["ratios"].as_object().unwrap();
        assert_eq!(ratios.len(), 8);
        assert!(
            ratios
                .keys()
                .all(|key| key.starts_with(&format!("{head}/")))
        );
        let reviews = checked["applied_text_reviews"].as_array().unwrap();
        assert_eq!(reviews.len(), usize::from(head == "e2e_rnnt"));
    }
}

#[test]
fn test_head_selection_cannot_mask_unexpected_reports() {
    let full = reviewed_report(&config());
    assert!(verify(&full, &[]).status.success());
    assert!(!verify(&full, &["--head", "rnnt"]).status.success());
    let partial = shard("rnnt");
    for head in ["e2e_rnnt", "unknown"] {
        assert!(!verify(&partial, &["--head", head]).status.success());
    }
    let mut invalid = partial.clone();
    invalid["heads"] = full["heads"].clone();
    assert!(!verify(&invalid, &[]).status.success());
    assert!(!verify(&invalid, &["--head", "rnnt"]).status.success());
    for (field, value) in [
        ("selected_head", json!(null)),
        ("selected_head", json!("e2e_rnnt")),
        ("protocol", json!(1)),
        ("reviewed_text_sha256", json!("0".repeat(64))),
    ] {
        let mut invalid = partial.clone();
        invalid[field] = value;
        assert!(!verify(&invalid, &["--head", "rnnt"]).status.success());
    }
}

#[test]
fn test_each_shard_requires_seven_pairs_and_pinned_inputs() {
    let config = config();
    for head in HEADS {
        for side in SIDES {
            let mut short = shard(head);
            short["heads"][head][side].as_array_mut().unwrap().pop();
            assert!(quality::check_selected(&config, &mut short, Some(head)).is_err());
        }
        let mut changed = shard(head);
        changed["assets"]["models"] = json!({});
        assert!(quality::check_selected(&config, &mut changed, Some(head)).is_err());
        let mut missing = shard(head);
        missing["audio_sha256"] = json!({});
        assert!(quality::check_selected(&config, &mut missing, Some(head)).is_err());
    }
}

#[test]
fn test_shard_rejects_resource_timing_and_transcript_regressions() {
    let config = config();
    for head in HEADS {
        for pointer in [
            "/cases/long.wav/seconds",
            "/load_seconds",
            "/first_seconds",
            "/peak_rss_kib",
            "/cases/long.wav/text",
        ] {
            let mut report = shard(head);
            for sample in report["heads"][head]["candidate"].as_array_mut().unwrap() {
                let value = sample.pointer_mut(pointer).unwrap();
                *value = if value.is_string() {
                    json!("unreviewed transcript")
                } else {
                    json!(value.as_f64().unwrap() * 2.0)
                };
            }
            assert!(
                quality::check_selected(&config, &mut report, Some(head)).is_err(),
                "{head}: {pointer}"
            );
        }
    }
}
