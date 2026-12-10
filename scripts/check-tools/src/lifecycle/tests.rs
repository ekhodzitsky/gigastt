//! Readiness and exact Unicode transcript length.
use super::*;
use serde_json::json;

#[test]
fn ready_requires_expected_native_model_and_available_slot() {
    let health = json!({"status":"ok","variant":"rnnt","model":"gigaam-v3-rnnt"});
    assert!(ready(&health, &json!({"status":"ready","pool_available":1})).is_ok());
    assert!(ready(&health, &json!({"status":"ready","pool_available":"1"})).is_ok());
    assert!(ready(&health, &json!({"status":"ready","pool_available":0})).is_err());
    assert!(
        ready(
            &health,
            &json!({"status":"initializing","pool_available":1})
        )
        .is_err()
    );
    assert!(
        ready(
            &json!({"status":"ok","model":"wrong"}),
            &json!({"status":"ready","pool_available":1})
        )
        .is_err()
    );
}

#[test]
fn transcript_requires_nonempty_text_and_counts_unicode_scalars() {
    assert_eq!(
        transcript(&json!({"text":"привет 👍"}), "first").unwrap(),
        "RESULT first http=200 text_chars=8"
    );
    assert!(transcript(&json!({"text":" \n\t"}), "empty").is_err());
    assert!(transcript(&json!({"text":3}), "bad").is_err());
}
