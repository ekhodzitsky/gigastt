//! Validate app-owned lifecycle REST replies without a Python runtime.
use anyhow::{Result, ensure};
use serde_json::Value;

pub fn ready(health: &Value, ready: &Value) -> Result<()> {
    ensure!(
        health["status"] == "ok" && health["variant"] == "rnnt",
        "unexpected /health: {health}"
    );
    ensure!(
        health["model"] == "gigaam-v3-rnnt",
        "unexpected model id: {health}"
    );
    let available = ready["pool_available"]
        .as_f64()
        .or_else(|| {
            ready["pool_available"]
                .as_str()
                .and_then(|value| value.parse().ok())
        })
        .unwrap_or(0.0);
    ensure!(
        ready["status"] == "ready" && available >= 1.0,
        "unexpected /ready: {ready}"
    );
    Ok(())
}

pub fn transcript(response: &Value, label: &str) -> Result<String> {
    let text = response["text"].as_str().unwrap_or_default();
    ensure!(
        !text.trim().is_empty(),
        "{label}: response has no non-empty text"
    );
    Ok(format!(
        "RESULT {label} http=200 text_chars={}",
        text.chars().count()
    ))
}

#[cfg(test)]
mod tests;
