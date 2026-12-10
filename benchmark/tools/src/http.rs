//! Localhost REST measurements with a new HTTP connection for each request.
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    thread,
    time::{Duration, Instant},
};

fn agent(timeout: Duration) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .max_idle_connections_per_host(0)
        .proxy(None)
        .build();
    config.into()
}

/// Preserve the readiness polling interval and timeout.
pub fn wait_ready(port: u16, timeout: Duration) -> Result<f64> {
    let agent = agent(Duration::from_secs(1));
    let url = format!("http://127.0.0.1:{port}/ready");
    let started = Instant::now();
    while started.elapsed() < timeout {
        if let Ok(response) = agent.get(&url).header("Connection", "close").call()
            && response.status() == 200
        {
            return Ok(started.elapsed().as_secs_f64());
        }
        thread::sleep(Duration::from_millis(100));
    }
    anyhow::bail!(
        "server on port {port} did not become ready within {:?}s",
        timeout.as_secs_f64()
    )
}

/// Time only the request and full response body, then parse the transcript.
pub fn transcribe(port: u16, data: &[u8]) -> Result<(String, f64)> {
    let agent = agent(Duration::from_secs(600));
    let url = format!("http://127.0.0.1:{port}/v1/transcribe");
    let request = agent
        .post(&url)
        .header("Content-Type", "application/octet-stream")
        .header("Connection", "close");
    let started = Instant::now();
    let mut response = request.send(data).context("transcribe request")?;
    let body = response.body_mut().read_to_string()?;
    let elapsed = started.elapsed().as_secs_f64();
    let parsed: Value = serde_json::from_str(&body)?;
    let text = parsed.get("text").map_or(Ok(""), |v| {
        v.as_str().context("transcript text must be a string")
    })?;
    Ok((text.trim().to_owned(), elapsed))
}
