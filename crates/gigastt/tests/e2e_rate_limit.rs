//! End-to-end rate-limiter test. Boots a real server with `--rate-limit-per-minute 30
//! --rate-limit-burst 1`, confirms the second request lands on 429 and that
//! waiting the refill window restores service.
//!
//! Requires the model (like the rest of the `e2e_*` suite).
//! Run with: `cargo test --test e2e_rate_limit -- --ignored`

mod common;

use std::time::Duration;

/// With `burst = 1`, the first request consumes the single token and every
/// subsequent request within the refill window must 429. After waiting the
/// refill interval (30 rpm → 1 token every 2 s) the bucket refills and the
/// follow-up succeeds.
#[ignore]
#[tokio::test]
async fn test_rate_limit_burst_then_refill() {
    let model_dir = common::model_dir();
    let limits = gigastt::server::RuntimeLimits {
        rate_limit_per_minute: 30,
        rate_limit_burst: 1,
        ..Default::default()
    };
    let (port, shutdown) = common::start_server_with_limits(&model_dir, limits).await;

    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/models");

    // First request consumes the single token.
    let r1 = client.get(&url).send().await.expect("first request");
    assert_eq!(r1.status().as_u16(), 200, "first request should succeed");

    // Second request immediately after must be rate-limited.
    let r2 = client.get(&url).send().await.expect("second request");
    assert_eq!(
        r2.status().as_u16(),
        429,
        "second request should be rate-limited, got {}",
        r2.status()
    );
    let retry_after = r2
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    assert_eq!(
        retry_after.as_deref(),
        Some("2"),
        "Retry-After header must match the refill interval (30 rpm → 2 s)"
    );
    let body_text = r2.text().await.expect("429 body readable");
    let body: serde_json::Value = serde_json::from_str(&body_text).expect("429 body is JSON");
    assert_eq!(body["code"], "rate_limited");
    assert_eq!(body["retry_after_ms"], 2000);

    // Wait more than the refill interval (2 s for 30 rpm) and retry.
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    let r3 = client.get(&url).send().await.expect("third request");
    assert_eq!(
        r3.status().as_u16(),
        200,
        "request should succeed after the refill window"
    );

    let _ = shutdown.send(());
}

#[cfg(unix)]
#[ignore = "requires the GigaAM model"]
#[tokio::test]
async fn test_sighup_enables_and_disables_rate_limits() {
    use gigastt::server::{ServerConfig, run_with_config_listener};
    let file = tempfile::NamedTempFile::new().unwrap();
    let (port, listener) = common::free_port().await;
    let mut config = ServerConfig::local(port);
    config.config_path = Some(file.path().into());
    let engine = gigastt::inference::Engine::load(&common::model_dir()).unwrap();
    let (stop, shutdown) = tokio::sync::oneshot::channel();
    let server = run_with_config_listener(engine, config, Some(shutdown), listener);
    let task = tokio::spawn(server);
    common::wait_for_ready(port, Duration::from_secs(30)).await;
    let url = format!("http://127.0.0.1:{port}/v1/models");
    let client = reqwest::Client::new();
    let status = || async { client.get(&url).send().await.unwrap().status().as_u16() };
    assert_eq!(status().await, 200);
    for (rpm, expected) in [(1, 429), (0, 200)] {
        let limits = format!("rate_limit_per_minute = {rpm}\nrate_limit_burst = 1\n");
        std::fs::write(file.path(), limits).unwrap();
        let sent = std::process::Command::new("kill")
            .args(["-HUP", &std::process::id().to_string()])
            .status()
            .unwrap();
        assert!(sent.success());
        tokio::time::timeout(Duration::from_secs(5), async {
            while status().await != expected {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("SIGHUP did not update admission");
        assert_eq!(status().await, expected);
    }
    stop.send(()).unwrap();
    task.await.unwrap().unwrap();
}
