//! Reject incomplete or invalid measured WER summaries.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

/// Verify that all required bundled measurements are present and acceptable.
pub fn check(data: &Value, threshold: f64, expected_samples: u64) -> Result<()> {
    ensure!(
        threshold.is_finite() && threshold >= 0.0 && expected_samples > 0,
        "invalid hosted threshold or expected sample count"
    );
    ensure!(
        data["pass"] == true
            && data["status"] == "measured"
            && data["skipped"] == false
            && data["set"] == "bundled"
            && data["samples"].as_u64() == Some(expected_samples),
        "expected complete, successful bundled measurements"
    );
    for key in [
        "wer",
        "rtf",
        "rss_after_load_mb",
        "rss_after_decode_mb",
        "cold_start_ms",
        "total_words",
        "audio_s",
    ] {
        let value = data[key]
            .as_f64()
            .with_context(|| format!("invalid measured {key}"))?;
        ensure!(value.is_finite() && value >= 0.0, "invalid measured {key}");
        ensure!(
            !matches!(key, "total_words" | "audio_s") || value != 0.0,
            "zero measured {key}"
        );
    }
    ensure!(
        data["wer"].as_f64().context("missing WER")? <= threshold,
        "WER {}% exceeds .github/wer-threshold.txt {threshold:?}%",
        data["wer"]
    );
    Ok(())
}

/// Check the positive case and every invalid result in the original checker.
pub fn self_test() -> Result<()> {
    let full = json!({
        "pass": true, "status": "measured", "skipped": false, "set": "bundled",
        "samples": 15, "wer": 13.0, "rtf": 0.5, "rss_after_load_mb": 600,
        "rss_after_decode_mb": 600, "cold_start_ms": 1000, "total_words": 75,
        "audio_s": 45
    });
    check(&full, 13.0, 15)?;
    for (key, value) in [
        ("pass", json!(false)),
        ("status", json!("skipped")),
        ("skipped", json!(true)),
        ("set", json!("external")),
        ("samples", json!(0)),
        ("samples", json!(14)),
        ("wer", json!(13.1)),
        ("wer", Value::Null),
        ("rtf", Value::Null),
        ("total_words", json!(0)),
        ("audio_s", json!(0)),
    ] {
        let mut changed = full.clone();
        changed[key] = value;
        ensure!(
            check(&changed, 13.0, 15).is_err(),
            "accepted invalid result {changed}"
        );
    }
    println!("WER summary self-test: ok");
    Ok(())
}
