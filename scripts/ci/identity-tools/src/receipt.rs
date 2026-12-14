//! Exact receipt shape and narrowly permitted CPU fingerprint mismatch.

use crate::{Result, Role, commands::Context, hex_sha, require};
use serde_json::{Value, json};

pub fn receipt(
    context: &Context,
    role: Role,
    evidence: &Evidence,
    software: Value,
) -> Result<Value> {
    let tree = context.git(&["rev-parse", &format!("{}^{{tree}}", evidence.head)])?;
    let base_tree = context.git(&["rev-parse", &format!("{}^{{tree}}", evidence.base)])?;
    Ok(json!({
        "schema": 1, "role": role.to_string(), "head": evidence.head, "tree": tree,
        "base": evidence.base, "base_tree": base_tree, "run": evidence.run,
        "attempt": evidence.attempt, "software": software
    }))
}

pub struct Evidence {
    pub head: String,
    pub base: String,
    pub run: u64,
    pub attempt: u64,
}

/// Bind a completed head-specific comparison to its exact revisions before recording it.
/// The comparison command owns quality checks and invalidates prior reports at startup.
pub fn verify_asr_measurement(
    report: &Value,
    head: &str,
    base: &str,
    candidate: &str,
) -> Result<()> {
    let heads = report["heads"].as_object().ok_or_else(crate::missing)?;
    require(
        report["protocol"] == 2
            && report["inputs_verified"] == true
            && report["selected_head"] == head
            && heads.len() == 1
            && heads.contains_key(head)
            && report["revisions"] == json!({"base":base, "candidate":candidate}),
        "ASR report differs from the physical comparison",
    )
}

/// Compare types, exact keys and collection lengths before trusting an older receipt.
pub fn same_structure(previous: &Value, current: &Value) -> bool {
    match (previous, current) {
        (Value::Object(prev), Value::Object(now)) => {
            prev.len() == now.len()
                && now
                    .iter()
                    .all(|(key, value)| prev.get(key).is_some_and(|old| same_structure(old, value)))
        }
        (Value::Array(prev), Value::Array(now)) => {
            prev.len() == now.len()
                && prev
                    .iter()
                    .zip(now)
                    .all(|(old, new)| same_structure(old, new))
        }
        (Value::String(prev), Value::String(now)) => !hex_sha(now, 64) || hex_sha(prev, 64),
        (Value::Number(prev), Value::Number(now)) => prev.is_f64() == now.is_f64(),
        (Value::Bool(_), Value::Bool(_)) | (Value::Null, Value::Null) => true,
        _ => false,
    }
}

/// A valid mismatch may search older anchors only for the CPU fingerprint, never other inputs.
pub fn receipt_matches(previous: &Value, expected: &Value, software: &Value) -> Result<bool> {
    require(
        same_structure(previous, expected),
        "physical receipt structure differs",
    )?;
    let mut identity = previous.clone();
    identity["software"] = software.clone();
    require(
        identity == *expected,
        "physical receipt source or run differs",
    )?;
    if previous == expected {
        return Ok(true);
    }
    let models = software.as_object().ok_or_else(crate::missing)?;
    let mismatched: Vec<_> = models
        .iter()
        .filter(|(key, value)| previous["software"][key.as_str()] != **value)
        .map(|(key, _)| key.as_str())
        .collect();
    require(
        mismatched == ["cpu"],
        "accepted physical input differs outside CPU fingerprint",
    )?;
    Ok(false)
}
