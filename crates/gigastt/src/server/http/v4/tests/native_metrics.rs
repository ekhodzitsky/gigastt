//! Exercise the real native upgrade handler and separate metrics listener.
use super::*;
use crate::server::ws::native_v4::NativeTestMode;
use axum::http::StatusCode;
use futures_util::{SinkExt, StreamExt};
use gigastt_core::protocol::native_v4::SUBPROTOCOL;
use std::{net::SocketAddr, time::Duration};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Message, client::IntoClientRequest, protocol::frame::coding::CloseCode},
};

type ClientSocket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct TestServer {
    address: SocketAddr,
    metrics_address: SocketAddr,
    client: reqwest::Client,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
    occupied_metrics: Option<TcpListener>,
}

impl TestServer {
    async fn start(enabled: bool, mode: NativeTestMode) -> Self {
        let primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let metrics_probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = primary.local_addr().unwrap();
        let metrics_address = metrics_probe.local_addr().unwrap();
        drop(primary);
        let occupied_metrics = if enabled {
            drop(metrics_probe);
            None
        } else {
            Some(metrics_probe)
        };
        let mut config = ServerConfig::local(address.port());
        config.metrics_enabled = enabled;
        config.metrics_listen = metrics_address;
        config.limits.pool_checkout_timeout_secs = 30;
        let decode: NativeRun =
            Arc::new(|_, _, _, _| panic!("file inference is not part of this test"));
        let (stop, shutdown) = oneshot::channel();
        let profile = FileProfile::new(decode, TranscriptStyle::Raw, FileFamily::V4);
        let task = tokio::spawn(profile.serve(
            config,
            Some(NativeV4Streaming::mock_for_metrics(mode)),
            Some(shutdown),
        ));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap();
        let server = Self {
            address,
            metrics_address,
            client,
            stop,
            task,
            occupied_metrics,
        };
        server.wait_until_ready().await;
        server
    }

    async fn wait_until_ready(&self) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                assert!(!self.task.is_finished());
                if self
                    .client
                    .get(format!("http://{}/ready", self.address))
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn connect(
        &self,
        query: &str,
        protocol: bool,
    ) -> Result<ClientSocket, tokio_tungstenite::tungstenite::Error> {
        let mut request = format!("ws://{}/v1/ws{query}", self.address)
            .into_client_request()
            .unwrap();
        if protocol {
            request
                .headers_mut()
                .insert("Sec-WebSocket-Protocol", SUBPROTOCOL.parse().unwrap());
        }
        tokio::time::timeout(Duration::from_secs(5), connect_async(request))
            .await
            .unwrap()
            .map(|(socket, _)| socket)
    }

    async fn expect_gauge(&self, expected: u32) {
        let sample = format!("gigastt_ws_active_connections {expected}");
        let url = format!("http://{}/metrics", self.metrics_address);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let body = self
                    .client
                    .get(&url)
                    .send()
                    .await
                    .unwrap()
                    .text()
                    .await
                    .unwrap();
                if body.lines().any(|line| line == sample) {
                    assert!(body.contains("# TYPE gigastt_ws_active_connections gauge"));
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("missing gauge sample {sample}"));
    }

    async fn finish(self) {
        self.stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), self.task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(self.occupied_metrics);
        TcpListener::bind(self.metrics_address).await.unwrap();
    }
}

async fn recv(socket: &mut ClientSocket) -> Message {
    tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
}

async fn expect_message(socket: &mut ClientSocket, kind: &str) -> serde_json::Value {
    let value: serde_json::Value =
        serde_json::from_str(&recv(socket).await.into_text().unwrap()).unwrap();
    assert_eq!(value["type"], kind);
    value
}

async fn expect_close(socket: &mut ClientSocket, expected: CloseCode) {
    let Message::Close(Some(frame)) = recv(socket).await else {
        panic!("expected close frame");
    };
    assert_eq!(frame.code, expected);
}

async fn stop(socket: &mut ClientSocket) {
    socket
        .send(Message::text(r#"{"type":"stop"}"#))
        .await
        .unwrap();
    expect_message(socket, "final").await;
    expect_close(socket, CloseCode::Normal).await;
}

#[tokio::test]
async fn test_v4_native_ws_metrics_lifecycle() {
    let server = TestServer::start(true, NativeTestMode::Success).await;
    server.expect_gauge(0).await;
    // Rejected handshakes never own an upgraded connection.
    assert!(server.connect("", false).await.is_err());
    let wrong_family = "?model_family=gigaam_v3";
    assert!(server.connect(wrong_family, true).await.is_err());
    server.expect_gauge(0).await;

    let mut first = server.connect("", true).await.unwrap();
    expect_message(&mut first, "ready").await;
    server.expect_gauge(1).await;

    let mut second = server.connect("", true).await.unwrap();
    expect_message(&mut second, "ready").await;
    server.expect_gauge(2).await;

    // Two model slots are occupied. An upgraded connection waiting for checkout
    // is still an open socket, and disconnect releases the count.
    let queued = server.connect("", true).await.unwrap();
    server.expect_gauge(3).await;
    drop(queued);
    server.expect_gauge(2).await;

    stop(&mut first).await;
    server.expect_gauge(1).await;
    drop(second);
    server.expect_gauge(0).await;
    server.finish().await;
}

#[tokio::test]
async fn test_v4_native_ws_metrics_failure_releases_count() {
    let server = TestServer::start(true, NativeTestMode::PacketFailure).await;
    server.expect_gauge(0).await;
    let mut socket = server.connect("", true).await.unwrap();
    expect_message(&mut socket, "ready").await;
    server.expect_gauge(1).await;
    socket.send(Message::binary(vec![0, 0])).await.unwrap();
    let error = expect_message(&mut socket, "error").await;
    assert_eq!(error["code"], "inference_error");
    expect_close(&mut socket, CloseCode::Error).await;
    server.expect_gauge(0).await;
    server.finish().await;

    let server = TestServer::start(true, NativeTestMode::StartFailure).await;
    server.expect_gauge(0).await;
    let mut socket = server.connect("", true).await.unwrap();
    let ended = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .unwrap();
    assert!(matches!(
        ended,
        None | Some(Err(_)) | Some(Ok(Message::Close(_)))
    ));
    server.expect_gauge(0).await;
    server.finish().await;
}

#[tokio::test]
async fn test_v4_native_ws_metrics_default_disabled() {
    let server = TestServer::start(false, NativeTestMode::Success).await;
    let url = format!("http://{}/metrics", server.address);
    let response = server.client.get(url).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let mut socket = server.connect("", true).await.unwrap();
    expect_message(&mut socket, "ready").await;
    stop(&mut socket).await;
    server.finish().await;
}

#[tokio::test]
async fn test_native_configure_locked_after_audio_without_transcript() {
    let server = TestServer::start(false, NativeTestMode::Success).await;
    let mut socket = server.connect("", true).await.unwrap();
    expect_message(&mut socket, "ready").await;
    socket.send(Message::binary(vec![0, 0])).await.unwrap();
    let configure = Message::text(r#"{"type":"configure"}"#);
    socket.send(configure).await.unwrap();
    let error = expect_message(&mut socket, "error").await;
    assert_eq!(error["code"], "configure_too_late");
    expect_close(&mut socket, CloseCode::Policy).await;
    server.finish().await;
}
