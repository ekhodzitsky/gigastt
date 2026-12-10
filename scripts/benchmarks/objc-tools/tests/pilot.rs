//! Diagnostic pilot retains fixed controls and cannot suppress a noisy range.
use gigastt_objc_tools::pilot::{self, REPEATED_LOADS};
use serde_json::{Value, json};

fn report() -> Value {
    let content = json!({".":{"directory":true},"model":{"sha256":"a".repeat(64)}});
    let mut snapshots = json!({});
    for (index, name) in pilot::ARMS.into_iter().enumerate() {
        snapshots[name] = json!({"content":content,"identity":{".":[index,0,0]}});
    }
    let binaries = json!({"ab_base":"b".repeat(64),"ab_candidate":"c".repeat(64),
        "aa_base":"b".repeat(64),"aa_candidate":"b".repeat(64)});
    let mut samples = Vec::new();
    for row in pilot::schedule() {
        let data = if row.phase == "key" {
            json!({"key_seconds":0.1,"meta_seconds":0.001})
        } else {
            json!({"load_seconds":vec![1.0;REPEATED_LOADS+1]})
        };
        samples.push(
            json!({"phase":row.phase,"round":row.index,"group":row.group,"arm":row.arm,
            "data":data,"binary_sha256":binaries[row.name()]}),
        );
    }
    json!({"binary_sha256":binaries,"cache_before":snapshots,"cache_after":snapshots,"samples":samples})
}

#[test]
fn test_schedule_exact_alternation_and_phase_counts() {
    let rows = pilot::schedule();
    assert_eq!(rows.len(), 84);
    let prefix = rows[..8]
        .iter()
        .map(|row| (row.phase, row.index, row.group, row.arm))
        .collect::<Vec<_>>();
    assert_eq!(
        prefix,
        [
            ("cpu", 0, "ab", "base"),
            ("cpu", 0, "ab", "candidate"),
            ("cpu", 0, "aa", "base"),
            ("cpu", 0, "aa", "candidate"),
            ("cpu", 1, "aa", "candidate"),
            ("cpu", 1, "aa", "base"),
            ("cpu", 1, "ab", "candidate"),
            ("cpu", 1, "ab", "base"),
        ]
    );
    for (phase, rows) in ["cpu", "cpu_and_ne", "key"]
        .into_iter()
        .zip(rows.chunks(28))
    {
        assert!(rows.iter().all(|row| row.phase == phase));
    }
}

#[test]
fn test_identical_and_separate_first_repeated_regressions() {
    let mut report = report();
    let summary = pilot::validate(&report).unwrap();
    assert_eq!(summary["ab_cache_content_equal"], true);
    assert!(
        summary["qualification"]
            .as_object()
            .unwrap()
            .values()
            .all(|value| value == "within_limit")
    );
    for row in report["samples"].as_array_mut().unwrap() {
        if row["group"] != "ab" || row["arm"] != "candidate" {
            continue;
        }
        if row["phase"] == "cpu" {
            row["data"]["load_seconds"][0] = json!(1.2);
        }
        if row["phase"] == "cpu_and_ne" {
            for value in &mut row["data"]["load_seconds"].as_array_mut().unwrap()[1..] {
                *value = json!(1.10);
            }
        }
    }
    let qualification = pilot::validate(&report).unwrap()["qualification"].clone();
    assert_eq!(qualification["cpu/first"], "regression");
    assert_eq!(qualification["cpu/repeated_median"], "within_limit");
    assert_eq!(qualification["cpu_and_ne/first"], "within_limit");
    assert_eq!(qualification["cpu_and_ne/repeated_median"], "regression");
}

#[test]
fn test_ctrl_instability_both_directions_and_single_outlier() {
    for ratio in [0.90, 1.10] {
        let mut report = report();
        for row in report["samples"].as_array_mut().unwrap() {
            if row["phase"] == "cpu" && row["group"] == "aa" && row["arm"] == "candidate" {
                row["data"]["load_seconds"] = json!(vec![ratio; REPEATED_LOADS + 1]);
            }
        }
        let qualification = pilot::validate(&report).unwrap()["qualification"].clone();
        assert_eq!(qualification["cpu/first"], "unstable_control");
        assert_eq!(qualification["cpu/repeated_median"], "unstable_control");
        assert_eq!(qualification["cpu_and_ne/first"], "within_limit");
    }
    let mut report = report();
    let row = report["samples"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|row| row["phase"] == "cpu" && row["group"] == "aa" && row["arm"] == "candidate")
        .unwrap();
    row["data"]["load_seconds"] = json!(vec![1.1; REPEATED_LOADS + 1]);
    let result = pilot::validate(&report).unwrap();
    assert_eq!(result["metrics"]["aa"]["cpu/first"]["median_ratio"], 1.0);
    assert_eq!(result["qualification"]["cpu/first"], "unstable_control");
    assert_eq!(result["control_pairs_within_limit"]["cpu/first"], 6);
}

#[test]
fn test_missing_reordered_and_invalid_timing_fail_closed() {
    let mut invalid = report();
    invalid["samples"].as_array_mut().unwrap().pop();
    assert!(pilot::validate(&invalid).is_err());
    let mut invalid = report();
    invalid["samples"].as_array_mut().unwrap().swap(0, 1);
    assert!(pilot::validate(&invalid).is_err());
    let mut invalid = report();
    invalid["samples"][0]["data"]["load_seconds"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert!(pilot::validate(&invalid).is_err());
    for value in [json!(0), json!(-1), json!(true), Value::Null] {
        let mut invalid = report();
        invalid["samples"][0]["data"]["load_seconds"][0] = value;
        assert!(pilot::validate(&invalid).is_err());
    }
}

#[test]
fn test_wrong_executable_or_control_cache_and_mutation_fail() {
    let mut invalid = report();
    invalid["binary_sha256"]["aa_candidate"] = json!("a".repeat(64));
    assert!(pilot::validate(&invalid).is_err());
    let mut invalid = report();
    invalid["samples"][0]["binary_sha256"] = json!("a".repeat(64));
    assert!(pilot::validate(&invalid).is_err());
    let mut invalid = report();
    for key in ["cache_before", "cache_after"] {
        invalid[key]["aa_candidate"]["content"]["model"]["sha256"] = json!("d".repeat(64));
    }
    assert!(pilot::validate(&invalid).is_err());
    let mut invalid = report();
    invalid["cache_after"]["aa_candidate"]["identity"]["."][0] = json!(7);
    assert!(pilot::validate(&invalid).is_err());
}

#[test]
fn test_different_ab_cache_diagnostic_only() {
    let mut changed = report();
    for key in ["cache_before", "cache_after"] {
        changed[key]["ab_candidate"]["content"]["model"]["sha256"] = json!("d".repeat(64));
    }
    let summary = pilot::validate(&changed).unwrap();
    assert_eq!(summary["ab_cache_content_equal"], false);
    assert!(
        summary["qualification"]
            .as_object()
            .unwrap()
            .values()
            .all(|value| value == "different_ab_caches")
    );
}
