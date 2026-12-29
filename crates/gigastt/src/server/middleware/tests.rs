use super::*;

#[tokio::test]
async fn test_metrics_release_idle_engine_before_soft_reload() {
    use crate::server::{ServerConfig, run_with_config_listener_reloadable};
    use gigastt_core::test_support::{load_rnnt_engine, write_rnnt_layout};

    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let builder: http::EngineBuilder = Arc::new(move || Ok(load_rnnt_engine(dir.path(), 1)?));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mut config = ServerConfig::local(addr.port());
    config.metrics_enabled = true;
    config.metrics_listen = "127.0.0.1:0".parse().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(run_with_config_listener_reloadable(
        builder().unwrap(),
        config,
        Some(rx),
        listener,
        Some(builder),
    ));
    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/v1/admin/reload?soft=true"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.json::<serde_json::Value>().await.unwrap()["soft_drained"],
        true
    );
    tx.send(()).unwrap();
    server.await.unwrap().unwrap();
}

#[test]
fn test_metric_path_label_bounds_cardinality() {
    // Known routes map to themselves.
    for known in [
        "/health",
        "/ready",
        "/v1/models",
        "/v1/transcribe",
        "/v1/transcribe/stream",
        "/v1/audio/transcriptions",
        "/v1/ws",
        "/metrics",
    ] {
        assert_eq!(metric_path_label(known), known);
    }
    // Anything else collapses to a single bounded label.
    assert_eq!(metric_path_label("/wp-login.php"), "other");
    assert_eq!(metric_path_label("/v1/transcribe/../etc"), "other");
    assert_eq!(metric_path_label("/"), "other");
    assert_eq!(metric_path_label("/v1/models/"), "other");
}

async fn request_id(supplied: Option<&str>) -> String {
    let app = axum::Router::new()
        .route("/test", axum::routing::get(|| async { "ok" }))
        .layer(axum::middleware::from_fn(request_id_middleware));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut request = reqwest::Client::new().get(format!("http://{addr}/test"));
    if let Some(id) = supplied {
        request = request.header("x-request-id", id);
    }
    let response = request.send().await.unwrap();
    server.abort();
    assert_eq!(response.status(), 200);
    response.headers()["x-request-id"]
        .to_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn test_request_id_middleware_generates_id() {
    assert!(uuid::Uuid::parse_str(&request_id(None).await).is_ok());
}

#[tokio::test]
async fn test_request_id_middleware_echoes_client_id() {
    let id = "my-custom-request-id-123";
    assert_eq!(request_id(Some(id)).await, id);
}

#[tokio::test]
async fn test_origin_middleware_integration() {
    // End-to-end check of the origin_middleware layer on a minimal
    // router. Uses real axum::serve + reqwest to catch regressions that
    // unit tests on `OriginPolicy` alone would miss — e.g. the middleware
    // attaching to the wrong routes, or `/health` accidentally being
    // guarded.
    use axum::Router;
    use axum::routing::get;

    let policy = Arc::new(OriginPolicy::loopback_only());
    let origin_layer = {
        let policy = policy.clone();
        axum::middleware::from_fn(move |req, next| {
            let policy = policy.clone();
            async move { origin_middleware(policy, req, next).await }
        })
    };
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/transcribe", get(|| async { "ok" }))
        .layer(origin_layer);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Allow the server to bind.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");

    // /health is exempt — monitoring probes work even when Origin is set.
    let r = client
        .get(format!("{base}/health"))
        .header("Origin", "https://evil.example.com")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "/health must skip the Origin guard");

    // Cross-origin request must be denied on /v1/*.
    let r = client
        .get(format!("{base}/v1/transcribe"))
        .header("Origin", "https://evil.example.com")
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.status(),
        403,
        "non-loopback Origin must receive 403 Forbidden"
    );
    let text = r.text().await.unwrap();
    let body: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["code"], "origin_denied");

    // Loopback origin is always allowed.
    let r = client
        .get(format!("{base}/v1/transcribe"))
        .header("Origin", "http://localhost:3000")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "loopback Origin must be allowed");
    assert_eq!(
        r.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000"),
        "CORS echo must mirror the incoming Origin (no wildcard by default)",
    );

    // No Origin header (curl, CLI, server-to-server) — policy allows
    // through without a CORS echo.
    let r = client
        .get(format!("{base}/v1/transcribe"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "requests without Origin must pass");

    // Attacker trying DNS continuation on the loopback prefix must be denied.
    let r = client
        .get(format!("{base}/v1/transcribe"))
        .header("Origin", "http://localhost.evil.example.com")
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.status(),
        403,
        "localhost.* DNS continuation must not impersonate loopback"
    );
}
