//! Separate API and metrics listeners, including rejection and shutdown paths.
use super::*;

fn metrics_test_decode() -> NativeRun {
    Arc::new(|_, _, _, _| {
        Ok(TranscribeResult {
            text: "speech".into(),
            words: vec![],
            duration_s: 1.0,
            confidence: None,
        })
    })
}

pub(super) fn profile() -> FileProfile {
    FileProfile::new(metrics_test_decode(), TranscriptStyle::Raw, FileFamily::V4)
}

pub(super) async fn check_listeners(enabled: bool, rate_limited: bool) {
    let primary_probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let primary = primary_probe.local_addr().unwrap();
    let metrics_probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_addr = metrics_probe.local_addr().unwrap();
    let mut config = ServerConfig::local(primary.port());
    config.metrics_enabled = enabled;
    config.metrics_listen = metrics_addr;
    config.limits.rate_limit_per_minute = u32::from(rate_limited);
    config.limits.rate_limit_burst = 1;
    drop(primary_probe);
    // When disabled, even an occupied configured metrics port must not prevent startup.
    let occupied = if enabled {
        drop(metrics_probe);
        None
    } else {
        Some(metrics_probe)
    };
    let server = TestServer::start(config, FileFamily::V4, metrics_test_decode(), 2);
    server.wait_until_ready().await;
    check_api(&server, rate_limited).await;
    if enabled {
        check_scrapes(&server, metrics_addr, rate_limited).await;
    }
    server.stop().await;
    drop(occupied);
    // The server owns and releases the metrics socket, including on shutdown.
    TcpListener::bind(metrics_addr).await.unwrap();
}

async fn check_api(server: &TestServer, rate_limited: bool) {
    let client = &server.client;
    if !rate_limited {
        assert_eq!(
            client
                .get(server.url("/metrics"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }
    let models = server.url("/v1/models");
    assert_eq!(
        client.get(&models).send().await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        client.get(&models).send().await.unwrap().status(),
        if rate_limited {
            StatusCode::TOO_MANY_REQUESTS
        } else {
            StatusCode::OK
        }
    );
}

async fn check_scrapes(server: &TestServer, metrics_addr: SocketAddr, rate_limited: bool) {
    let client = &server.client;
    if !rate_limited {
        for method in ["X-FIXTURE-A", "X-FIXTURE-B"] {
            assert_eq!(
                client
                    .request(method.parse().unwrap(), server.url("/v1/models"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::METHOD_NOT_ALLOWED
            );
        }
    }
    let scrape = format!("http://{metrics_addr}/metrics");
    for _ in 0..2 {
        let response = client.get(&scrape).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CONTENT_TYPE],
            "text/plain; version=0.0.4; charset=utf-8"
        );
        let body = response.text().await.unwrap();
        check_counts(&body, rate_limited);
    }
}

fn check_counts(body: &str, rate_limited: bool) {
    let successes = if rate_limited { 1 } else { 2 };
    assert!(body.contains(&format!(
        r#"gigastt_http_requests_total{{method="GET",path="/v1/models",status="200"}} {successes}"#
    )));
    if rate_limited {
        assert!(body.contains(
            r#"gigastt_http_requests_total{method="GET",path="/v1/models",status="429"} 1"#
        ));
        assert!(body.contains("gigastt_rate_limit_rejections_total 1"));
    } else {
        assert!(body.contains(
            r#"gigastt_http_requests_total{method="other",path="/v1/models",status="405"} 2"#
        ));
        assert!(!body.contains("X-FIXTURE"));
    }
    assert!(body.contains(
        r#"gigastt_http_request_duration_seconds_count{method="GET",path="/v1/models"} 2"#
    ));
    assert!(!body.contains("gigastt_pool_"));
    assert!(!body.contains("gigastt_inference_"));
    assert!(!body.contains("gigastt_ws_active_connections"));
    assert!(!body.contains(r#"path="/metrics",status="200""#));
}

pub(super) async fn wait_until_scrapable(
    server: &tokio::task::JoinHandle<anyhow::Result<()>>,
    address: SocketAddr,
) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
        .unwrap();
    let url = format!("http://{address}/metrics");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if client
                .get(&url)
                .send()
                .await
                .is_ok_and(|r| r.status() == StatusCode::OK)
            {
                break;
            }
            assert!(!server.is_finished());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}
