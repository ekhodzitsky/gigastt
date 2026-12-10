//! Model-free fail-closed whole-ASR acceptance and reviewed punctuation controls.

mod common;
use common::{config, report, reviewed_report};
use gigastt_asr_tools::{CASES, SIDES, digest, quality, read_json};
use serde_json::{Value, json};

#[test]
fn test_exact_reviewed_pair_passes_and_reports_review() {
    let config = config();
    let mut r = reviewed_report(&config);
    let ratios = quality::check(&config, &mut r).unwrap();
    assert_eq!(ratios.as_object().unwrap().len(), 16);
    assert_eq!(r["applied_text_reviews"].as_array().unwrap().len(), 1);
    assert_eq!(r["applied_text_reviews"][0]["case"], "long.wav");
}

#[test]
fn test_review_never_changes_protocol_one_acceptance() {
    let config = config();
    let mut r = reviewed_report(&config);
    r["protocol"] = json!(1);
    assert!(
        quality::check(&config, &mut r)
            .unwrap_err()
            .to_string()
            .contains("transcript changed")
    );
}

#[test]
fn test_review_rejects_content_and_other_punctuation_changes() {
    let config = config();
    for (old, new) in [
        ("тенге", "рублей"),
        ("60 000", "61 000"),
        ("будет", "не будет"),
        ("?", "!"),
    ] {
        let mut r = reviewed_report(&config);
        for sample in r["heads"]["e2e_rnnt"]["candidate"].as_array_mut().unwrap() {
            let text = sample["cases"]["long.wav"]["text"]
                .as_str()
                .unwrap()
                .replacen(old, new, 1);
            sample["cases"]["long.wav"]["text"] = json!(text);
        }
        assert!(quality::check(&config, &mut r).is_err(), "{old}");
    }
}

#[test]
fn test_review_rejects_wrong_scope_and_missing_fingerprint() {
    let config = config();
    let mutations: [fn(&mut Value); 5] = [
        |r| r["revisions"]["base"] = json!("c".repeat(40)),
        |r| r["assets"]["models"]["rnnt"] = json!({}),
        |r| {
            r.as_object_mut().unwrap().remove("reviewed_text_sha256");
        },
        |r| r["reviewed_text_sha256"] = json!("0".repeat(64)),
        |r| r["heads"]["rnnt"] = r["heads"]["e2e_rnnt"].clone(),
    ];
    for mutate in mutations {
        let mut r = reviewed_report(&config);
        mutate(&mut r);
        assert!(quality::check(&config, &mut r).is_err());
    }
    let mut r = reviewed_report(&config);
    for side in SIDES {
        for sample in r["heads"]["e2e_rnnt"][side].as_array_mut().unwrap() {
            sample["cases"]["golos_01.wav"]["text"] = sample["cases"]["long.wav"]["text"].clone();
        }
    }
    assert!(quality::check(&config, &mut r).is_err());
}

#[test]
fn test_review_does_not_allow_mixed_repetitions() {
    let config = config();
    let mut r = reviewed_report(&config);
    r["heads"]["e2e_rnnt"]["candidate"][3]["cases"]["long.wav"]["text"] =
        r["heads"]["e2e_rnnt"]["base"][0]["cases"]["long.wav"]["text"].clone();
    assert!(
        quality::check(&config, &mut r)
            .unwrap_err()
            .to_string()
            .contains("repetition")
    );
}

fn regress(r: &mut Value, head: &str, metric: &str, factor: f64) {
    for sample in r["heads"][head]["candidate"].as_array_mut().unwrap() {
        if CASES.contains(&metric) {
            let field = &mut sample["cases"][metric]["seconds"];
            *field = json!(field.as_f64().unwrap() * factor);
        } else {
            sample[metric] = json!(sample[metric].as_f64().unwrap() * factor);
            if metric == "rss_kib" {
                sample["peak_rss_kib"] = json!(sample["peak_rss_kib"].as_f64().unwrap() * factor);
            }
        }
    }
}

#[test]
fn test_review_does_not_allow_resource_or_latency_regression() {
    let config = config();
    for metric in ["load_seconds", "first_seconds", "rss_kib", "peak_rss_kib"]
        .into_iter()
        .chain(CASES)
    {
        let mut r = reviewed_report(&config);
        regress(&mut r, "e2e_rnnt", metric, 2.0);
        assert!(
            quality::check(&config, &mut r)
                .unwrap_err()
                .to_string()
                .contains("ASR regression")
        );
    }
}

#[test]
fn test_review_itself_rejects_lexical_change() {
    let mut config = config();
    let mut r = reviewed_report(&config);
    let mut document = read_json(&config.review_file).unwrap();
    document["reviews"][0]["candidate_text"] = json!(format!(
        "{} нет",
        document["reviews"][0]["candidate_text"].as_str().unwrap()
    ));
    let temp = tempfile::tempdir().unwrap();
    config.review_file = temp.path().join("reviews.json");
    std::fs::write(&config.review_file, document.to_string()).unwrap();
    r["reviewed_text_sha256"] = json!(digest(&config.review_file).unwrap());
    assert!(
        quality::check(&config, &mut r)
            .unwrap_err()
            .to_string()
            .contains("lexical")
    );
}

#[test]
fn test_equal_pair_passes() {
    let config = config();
    let mut r = report(&config);
    assert_eq!(
        quality::check(&config, &mut r)
            .unwrap()
            .as_object()
            .unwrap()
            .len(),
        16
    );
}

#[test]
fn test_twofold_regression_in_each_phase_fails() {
    let config = config();
    for metric in ["load_seconds", "first_seconds", "rss_kib", "peak_rss_kib"]
        .into_iter()
        .chain(CASES)
    {
        let mut r = report(&config);
        regress(&mut r, "rnnt", metric, 2.0);
        assert!(
            quality::check(&config, &mut r)
                .unwrap_err()
                .to_string()
                .contains("ASR regression")
        );
    }
}

fn invalid_mutations() -> [fn(&mut Value); 15] {
    [
        |r| r["cpu_affinity"] = json!([0, 0]),
        |r| r["heads"]["rnnt"]["candidate"][0]["cpu_affinity"] = json!("2-3"),
        |r| r["heads"]["rnnt"]["candidate"][0]["cases"][CASES[0]]["iterations"] = json!(1),
        |r| {
            r.as_object_mut().unwrap().remove("inputs_verified");
        },
        |r| r["protocol"] = json!(true),
        |r| r["heads"]["rnnt"]["candidate"][0]["pool_size"] = json!(true),
        |r| r["heads"]["rnnt"]["candidate"][0]["first_text"] = json!({}),
        |r| {
            r["heads"].as_object_mut().unwrap().remove("e2e_rnnt");
        },
        |r| {
            r["heads"]["rnnt"]["base"].as_array_mut().unwrap().pop();
        },
        |r| r["assets"]["models"]["rnnt"] = json!({}),
        |r| {
            r["binary_sha256"]
                .as_object_mut()
                .unwrap()
                .remove("candidate");
        },
        |r| {
            r["heads"]["rnnt"]["candidate"][0]["cases"]
                .as_object_mut()
                .unwrap()
                .remove(CASES[0]);
        },
        |r| r["heads"]["rnnt"]["candidate"][0]["provider"] = json!("cuda"),
        |r| r["heads"]["rnnt"]["candidate"][0]["cases"][CASES[0]]["text"] = json!("привет"),
        |r| r["heads"]["rnnt"]["candidate"][0]["cases"][CASES[0]]["duration"] = json!(2),
    ]
}

#[test]
fn test_missing_invalid_or_changed_evidence_fails() {
    let config = config();
    let mutations = invalid_mutations();
    for mutate in mutations {
        let mut r = report(&config);
        mutate(&mut r);
        assert!(quality::check(&config, &mut r).is_err());
    }
}

#[test]
fn test_invalid_numeric_measurements_fail() {
    let config = config();
    for value in [
        Value::Null,
        json!(true),
        json!(0),
        json!(-1),
        json!("NaN"),
        json!("Infinity"),
    ] {
        let mut r = report(&config);
        r["heads"]["rnnt"]["candidate"][0]["load_seconds"] = value;
        assert!(quality::check(&config, &mut r).is_err());
    }
}

#[test]
fn test_one_outlier_does_not_mask_or_create_regression() {
    let config = config();
    let mut r = report(&config);
    r["heads"]["rnnt"]["candidate"][0]["load_seconds"] = json!(5.0);
    quality::check(&config, &mut r).unwrap();
    for sample in &mut r["heads"]["rnnt"]["candidate"].as_array_mut().unwrap()[1..] {
        sample["load_seconds"] = json!(2.0);
    }
    assert!(quality::check(&config, &mut r).is_err());
}
