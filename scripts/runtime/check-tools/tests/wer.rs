//! WER acceptance parity and fail-closed numeric validation.

use gigastt_check_tools::wer;
use serde_json::json;

#[test]
fn test_original_self_test() {
    wer::self_test().unwrap();
}

#[test]
fn test_invalid_numeric_types_and_thresholds() {
    let data = json!({
        "pass":true,"status":"measured","skipped":false,"set":"bundled","samples":15,
        "wer":13.0,"rtf":0.5,"rss_after_load_mb":600,"rss_after_decode_mb":600,
        "cold_start_ms":1000,"total_words":75,"audio_s":45
    });
    for (key, value) in [
        ("samples", json!(15.0)),
        ("pass", json!(1)),
        ("skipped", json!(0)),
        ("total_words", json!(true)),
        ("rss_after_load_mb", json!(-1)),
        ("wer", json!("13")),
    ] {
        let mut changed = data.clone();
        changed[key] = value;
        assert!(wer::check(&changed, 13.0, 15).is_err());
    }
    assert!(wer::check(&data, f64::NAN, 15).is_err());
    assert!(wer::check(&data, 13.0, 0).is_err());
    assert!(wer::check(&data, -1.0, 15).is_err());
}
