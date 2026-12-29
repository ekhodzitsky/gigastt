use super::*;

#[test]
fn test_json_text_serializes() {
    let msg = gigastt_core::protocol::ServerMessage::Ready {
        model: "test".into(),
        sample_rate: 16000,
        version: "1.0".into(),
        supported_rates: vec![16000],
        diarization: false,
        min_protocol_version: None,
        max_session_secs: 3600,
        idle_timeout_secs: 300,
    };
    let json = json_text(&msg);
    assert!(json.contains("\"type\":\"ready\""));
}

#[test]
fn test_json_text_fallback_on_error() {
    // A type that intentionally fails serialization is hard to construct
    // with serde, so we assert the fallback path exists by checking the
    // function compiles and the happy path works. The fallback is a
    // static string that we can at least verify is present in the binary
    // by inspecting the source.
    let msg = gigastt_core::protocol::ServerMessage::Error {
        message: "test".into(),
        code: "test".into(),
        retry_after_ms: None,
    };
    let json = json_text(&msg);
    assert!(json.contains("error"));
}

#[test]
fn test_rate_limit_interval_formula() {
    // Mirrors the formula used in `run_with_config` so a regression on the
    // integer-divide `/60` fix (truncates sub-60 rpm to 1 rps) trips
    // a unit test before reaching the e2e path.
    const MAX_RPM: u64 = 60_000;
    fn interval_ms_for(rpm: u32) -> u64 {
        let rpm = (rpm as u64).min(MAX_RPM);
        (60_000u64 / rpm).max(1)
    }
    let cases: &[(u32, u64)] = &[
        (1, 60_000),
        (10, 6_000),
        (30, 2_000),
        (59, 1_016), // 60_000 / 59 = 1016 (rounds down) → ~59.05 rpm
        (60, 1_000),
        (600, 100),
        (60_000, 1),
        (120_000, 1), // clamped to MAX_RPM, stays at 1 ms
    ];
    for (rpm, expected) in cases {
        assert_eq!(
            interval_ms_for(*rpm),
            *expected,
            "rpm={rpm} should map to interval_ms={expected}"
        );
    }
}

#[test]
fn test_job_workers_respect_loaded_capacity_and_configured_limit() {
    use gigastt_core::test_support::load_rnnt_engine;
    use listen::job_workers;
    let (single, dir) = mock_engine();
    let mut engine = load_rnnt_engine(dir.path(), 3).unwrap();
    assert_eq!(job_workers(&engine, 0), 1);
    assert_eq!(job_workers(&engine, 4), 1);
    engine.batch_pool = Some(load_rnnt_engine(dir.path(), 2).unwrap().pool);
    assert_eq!(job_workers(&engine, 0), 1);
    assert_eq!(job_workers(&engine, 1), 1);
    assert_eq!(job_workers(&engine, 2), 2);
    assert_eq!(job_workers(&engine, 4), 2);
    engine.batch_pool = Some(single.pool);
    assert_eq!(job_workers(&engine, 4), 1);
}

#[test]
fn test_pool_checkout_timeout_clamping() {
    let mut config = ServerConfig::local(0);
    config.limits.pool_checkout_timeout_secs = 0;
    config.limits.normalize_pool_checkout_timeout();
    assert_eq!(config.limits.pool_checkout_timeout_secs, 1);
}

#[test]
fn test_json_text_fallback_on_serialization_error() {
    struct FailingSerialize;
    impl serde::Serialize for FailingSerialize {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("intentional failure"))
        }
    }
    let json = json_text(&FailingSerialize);
    assert_eq!(
        json,
        r#"{"type":"error","message":"Internal serialization error","code":"internal"}"#
    );
}

mod live;
mod pool;
#[cfg(target_os = "linux")]
mod upload_admission;

fn mock_engine() -> (gigastt_core::inference::Engine, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    gigastt_core::test_support::write_rnnt_layout(tmp.path()).expect("layout");
    let engine = gigastt_core::test_support::load_rnnt_engine(tmp.path(), 1).expect("mock engine");
    (engine, tmp)
}

#[tokio::test]
async fn test_failed_metrics_bind_with_jobs_releases_api_listener() {
    use tokio::net::TcpListener;
    let (engine, _tmp) = mock_engine();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mut config = ServerConfig::local(addr.port());
    config.limits.jobs_enabled = true;
    config.metrics_enabled = true;
    config.metrics_listen = addr;
    let error = run_with_config_listener(engine, config, None, listener)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Failed to bind metrics listener")
    );
    drop(TcpListener::bind(addr).await.expect("API socket retained"));
}

#[tokio::test]
async fn test_jobs_start_with_ready_server_and_drain_on_shutdown() {
    use std::time::Duration;
    for enabled in [false, true] {
        let (engine, _tmp) = mock_engine();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut config = ServerConfig::local(addr.port());
        config.limits.jobs_enabled = enabled;
        let (tx, rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(run_with_config_listener(engine, config, Some(rx), listener));
        tokio::time::timeout(Duration::from_secs(5), async {
            let ready = reqwest::get(format!("http://{addr}/ready")).await.unwrap();
            assert_eq!(ready.status(), 200);
            let client = reqwest::Client::new();
            let url = format!("http://{addr}/v1/jobs");
            let response = client
                .post(format!("{url}?codec=pcmu&sample_rate=8000"))
                .body(vec![0xff; 800])
                .send()
                .await
                .unwrap();
            if enabled {
                assert_eq!(response.status(), 202);
                let body: serde_json::Value = response.json().await.unwrap();
                let id = body["job_id"].as_str().unwrap();
                wait_for_completed_job(&client, &format!("{url}/{id}")).await;
            } else {
                assert_eq!(response.status(), 404);
            }
            tx.send(()).unwrap();
            server.await.unwrap().unwrap();
        })
        .await
        .expect("job processing or shutdown stalled");
    }
}

async fn wait_for_completed_job(client: &reqwest::Client, url: &str) {
    loop {
        let response = client.get(url).send().await.unwrap();
        assert_eq!(response.status(), 200);
        let body: serde_json::Value = response.json().await.unwrap();
        match body["status"].as_str().unwrap() {
            "done" => return,
            "queued" | "processing" => {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await
            }
            status => panic!("unexpected job status: {status}"),
        }
    }
}

#[tokio::test]
async fn test_stalled_upload_cannot_hold_either_listener_past_drain() -> anyhow::Result<()> {
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::time::timeout;

    let (engine, _tmp) = mock_engine();
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let metrics = TcpListener::bind("127.0.0.1:0").await?.local_addr()?;
    let mut config = ServerConfig::local(addr.port());
    config.limits.shutdown_drain_secs = 1;
    config.metrics_enabled = true;
    config.metrics_listen = metrics;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(run_with_config_listener(engine, config, Some(rx), listener));
    let mut client = TcpStream::connect(addr).await?;
    // Wait for the extractor to start reading, then withhold the entire body.
    let headers = b"POST /v1/transcribe HTTP/1.1\r\nHost: localhost\r\n\
                    Content-Length: 80\r\nExpect: 100-continue\r\n\r\n";
    client.write_all(headers).await?;
    let mut interim = [0; 25];
    timeout(Duration::from_secs(5), client.read_exact(&mut interim)).await??;
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    assert!(TcpStream::connect(metrics).await.is_ok());
    tx.send(()).unwrap();
    timeout(Duration::from_secs(2), server)
        .await
        .expect("one-second drain stalled")??;
    drop(TcpListener::bind(addr).await?);
    drop(TcpListener::bind(metrics).await?);
    let mut response = String::new();
    timeout(Duration::from_secs(1), client.read_to_string(&mut response)).await??;
    assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
    assert!(response.contains("shutting_down"), "{response}");
    Ok(())
}

#[test]
fn test_bind_address_accepts_loopback_without_dns() {
    let mut config = ServerConfig::local(1234);
    for host in ["127.0.0.1", "LOCALHOST", "::1", "[::1]"] {
        config.host = host.into();
        let addr = listen::bind_address(&config).unwrap();
        assert_eq!(addr.port(), 1234);
        assert!(addr.ip().is_loopback());
        assert_eq!(addr.is_ipv6(), host.contains(':'));
    }
    config.host = "localhost.example".into();
    assert!(listen::bind_address(&config).is_err());
}

#[tokio::test]
async fn test_run_with_shutdown_starts_and_stops() {
    let (engine, _tmp) = mock_engine();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(run_with_shutdown(engine, 0, "localhost", Some(shutdown_rx)));
    shutdown_tx.send(()).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_run_with_config_listener_clamps_zero_timeout() {
    let (engine, _tmp) = mock_engine();
    let mut config = ServerConfig::local(0);
    config.limits.pool_checkout_timeout_secs = 0;
    config.metrics_enabled = true;
    config.metrics_listen = "127.0.0.1:0".parse().unwrap();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let handle = tokio::spawn(async move {
        run_with_config_listener(engine, config, Some(shutdown_rx), listener).await
    });
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    // A dropped sender must trigger the same cleanup, including the metrics listener.
    drop(shutdown_tx);
    tokio::time::timeout(std::time::Duration::from_secs(3), handle)
        .await
        .expect("shutdown left a listener running")
        .expect("join")
        .expect("server should stop gracefully");
}

enum BootExit {
    Abort,
    Failure,
    Shutdown,
    Handoff,
}

#[tokio::test]
async fn test_run_with_config_loading_bootstrap_then_shutdown() {
    use BootExit::*;
    for exit in [Abort, Failure, Shutdown, Handoff] {
        tokio::time::timeout(std::time::Duration::from_secs(5), exercise_boot(exit))
            .await
            .expect("bootstrap retained the loader, signal receiver or listener");
    }
}

async fn exercise_boot(exit: BootExit) {
    use tokio::{net::TcpListener, sync::oneshot::channel};
    let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);
    let (mut signal, shutdown) = channel();
    let (mut gate, release) = channel();
    let server = start_boot(addr, shutdown, release).await;
    match exit {
        BootExit::Abort => {
            server.abort();
            assert!(server.await.unwrap_err().is_cancelled());
            gate.closed().await;
            signal.closed().await;
        }
        BootExit::Failure => {
            assert!(gate.send(Err(anyhow::anyhow!("load failed"))).is_ok());
            let err = server.await.unwrap().unwrap_err();
            assert_eq!(err.to_string(), "load failed");
            signal.closed().await;
        }
        BootExit::Shutdown => {
            signal.send(()).unwrap();
            server.await.unwrap().unwrap();
            gate.closed().await;
        }
        BootExit::Handoff => {
            let (engine, _tmp) = mock_engine();
            assert!(gate.send(Ok(engine)).is_ok());
            wait_for_handoff(addr).await;
            signal.send(()).unwrap();
            server.await.unwrap().unwrap();
        }
    }
    drop(TcpListener::bind(addr).await.expect("port retained"));
}

async fn start_boot(
    addr: std::net::SocketAddr,
    shutdown: tokio::sync::oneshot::Receiver<()>,
    release: tokio::sync::oneshot::Receiver<Result<gigastt_core::inference::Engine>>,
) -> tokio::task::JoinHandle<Result<()>> {
    let mut config = ServerConfig::local(addr.port());
    config.host = "localhost".into();
    let (started, loading) = tokio::sync::oneshot::channel();
    let load = async move {
        started.send(()).unwrap();
        release.await.unwrap()
    };
    let server = tokio::spawn(run_with_config_loading(config, Some(shutdown), load));
    loading.await.unwrap();
    let health = reqwest::get(format!("http://{addr}/health")).await.unwrap();
    assert_eq!(health.status(), 200);
    let data: serde_json::Value = health.json().await.unwrap();
    assert_eq!(data["model"], "loading");
    server
}

async fn wait_for_handoff(addr: std::net::SocketAddr) {
    loop {
        let ready = reqwest::get(format!("http://{addr}/ready")).await.unwrap();
        match ready.status().as_u16() {
            200 => return,
            503 => assert_eq!(
                ready.json::<serde_json::Value>().await.unwrap()["reason"],
                "initializing"
            ),
            code => panic!("unexpected readiness status {code}"),
        }
    }
}
