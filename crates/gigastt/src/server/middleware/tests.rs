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
    let mut request = reqwest::Client::new().get(format!("{}/test", serve(app).await));
    if let Some(id) = supplied {
        request = request.header("x-request-id", id);
    }
    let response = request.send().await.unwrap();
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
    let policy = Arc::new(OriginPolicy::loopback_only());
    let app = axum::Router::new()
        .route("/health", axum::routing::get(|| async { "ok" }))
        .route("/v1/transcribe", axum::routing::get(|| async { "ok" }))
        .layer(axum::middleware::from_fn(move |req, next| {
            origin_middleware(policy.clone(), req, next)
        }));
    let base = serve(app).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/transcribe");
    let evil = "https://evil.example.com";
    let local = "http://localhost:3000";
    let health = client.get(format!("{base}/health")).header("Origin", evil);
    assert_eq!(health.send().await.unwrap().status(), 200);
    let request = |origin: &str| client.get(&url).header("Origin", origin).send();
    for origin in [evil, "http://localhost.evil.example.com"] {
        let denied = request(origin).await.unwrap();
        assert_eq!(denied.status(), 403, "{origin}");
        let body: serde_json::Value = denied.json().await.unwrap();
        assert_eq!(body["code"], "origin_denied");
    }
    let allowed = request(local).await.unwrap();
    assert_eq!(allowed.status(), 200);
    assert_eq!(allowed.headers()["access-control-allow-origin"], local);
    assert_eq!(client.get(&url).send().await.unwrap().status(), 200);
}

async fn serve(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn test_legacy_metrics_bound_extension_methods() {
    use crate::server::metrics::register_http_metrics;
    use gigastt_core::test_support::{load_rnnt_engine, write_rnnt_layout};

    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let engine = load_rnnt_engine(dir.path(), 1).unwrap();
    let registry = Arc::new(register_http_metrics());
    let state = Arc::new(http::AppState {
        engine: Arc::new(arc_swap::ArcSwap::from_pointee(engine)),
        engine_builder: None,
        reload_lock: Default::default(),
        limits: Default::default(),
        metrics_registry: Some(registry.clone()),
        shutdown: Default::default(),
        tracker: Default::default(),
        jobs: None,
    });
    let layer = axum::middleware::from_fn_with_state(state, http_metrics_middleware);
    let app = axum::Router::new()
        .route("/v1/models", axum::routing::get(|| async { "ok" }))
        .layer(layer);
    let url = format!("{}/v1/models", serve(app).await);
    let client = reqwest::Client::new();
    assert_eq!(client.get(&url).send().await.unwrap().status(), 200);
    for index in 0..64 {
        let method = format!("CUSTOM{index}").parse().unwrap();
        let response = client.request(method, &url).send().await.unwrap();
        assert_eq!(response.status(), 405);
    }
    let text = registry.render_prometheus();
    assert!(!text.contains("CUSTOM"));
    for sample in [
        r#"gigastt_http_requests_total{method="other",path="/v1/models",status="405"} 64"#,
        r#"gigastt_http_request_duration_seconds_count{method="other",path="/v1/models"} 64"#,
        r#"gigastt_http_requests_total{method="GET",path="/v1/models",status="200"} 1"#,
    ] {
        assert!(text.lines().any(|line| line == sample), "{sample}");
    }
}
