//! End-to-end coverage tests for REST/SSE handler paths that the existing
//! e2e_rest suite does not exercise: the SSE inference loop driven by real
//! speech, the inference-timeout-disabled branch, and the pool-timeout metrics
//! paths for both the batch transcribe and SSE handlers.
//!
//! All model-gated (`#[ignore]`); run with:
//! `cargo test --test e2e_http_cov -- --ignored --test-threads=1`.

mod common;

use futures_util::SinkExt;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/golos_00.wav");

/// SSE streaming of a real speech clip must drive the per-chunk inference loop
/// and emit `data:` events (covers the chunk-iterate / process_chunk / send-seg
/// / finish_stream path in `transcribe_stream`).
#[ignore = "requires the GigaAM model (~225 MB INT8)"]
#[tokio::test]
async fn test_sse_stream_real_speech_emits_segments() {
    let md = common::model_dir();
    let (port, shutdown) = common::start_server(&md).await;

    let wav = std::fs::read(FIXTURE).expect("read fixture");
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://127.0.0.1:{port}/v1/transcribe/stream"))
        .body(wav)
        .send()
        .await
        .expect("sse request");
    assert!(resp.status().is_success(), "SSE status: {}", resp.status());

    // The handler transcribes the whole file then ends the stream, so reading the
    // full body collects every event.
    let text = resp.text().await.expect("sse body");
    assert!(
        text.contains("data:"),
        "expected SSE data events, got: {text:?}"
    );

    let _ = shutdown.send(());
}

/// With `inference_timeout_secs = 0` the REST transcribe path takes the
/// timeout-disabled branch (`handle.await` directly) instead of wrapping the
/// blocking run in a `tokio::time::timeout`.
#[ignore = "requires the GigaAM model (~225 MB INT8)"]
#[tokio::test]
async fn test_transcribe_inference_timeout_disabled() {
    let md = common::model_dir();
    let limits = gigastt::server::RuntimeLimits {
        inference_timeout_secs: 0,
        ..Default::default()
    };
    let (port, shutdown) = common::start_server_with_limits(&md, limits).await;

    let wav = std::fs::read(FIXTURE).expect("read fixture");
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://127.0.0.1:{port}/v1/transcribe"))
        .body(wav)
        .send()
        .await
        .expect("transcribe request");
    assert!(
        resp.status().is_success(),
        "transcribe status: {}",
        resp.status()
    );

    let _ = shutdown.send(());
}

// Hold both sessions until checkout expires. Verify the HTTP response and
// dedicated metrics endpoint for both regular and streaming transcription.
async fn check_pool_timeout(path: &str) {
    let (port, metrics, shutdown) = common::start_server_with_metrics(&common::model_dir()).await;
    let mut held = Vec::new();
    for _ in 0..2 {
        held.push(common::ws_connect(port).await);
    }
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/{path}");
    let request = client.post(url).body(common::generate_wav(1, 16000));
    let response = tokio::time::timeout(Duration::from_secs(40), request.send())
        .await
        .expect("checkout timeout response")
        .expect("http request");
    assert_eq!(response.status(), 503, "{path}");
    let text = reqwest::get(format!("http://127.0.0.1:{metrics}/metrics"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        text.lines()
            .any(|line| line == "gigastt_pool_timeouts_total 1"),
        "{text}"
    );
    for (mut sink, mut stream, _) in held {
        use futures_util::StreamExt;
        let _ = sink.send(Message::text(r#"{"type":"stop"}"#)).await;
        let _ = tokio::time::timeout(Duration::from_secs(5), stream.next()).await;
    }
    let _ = shutdown.send(());
}

#[ignore = "requires the GigaAM model (~225 MB INT8); ~30s"]
#[tokio::test]
async fn test_transcribe_pool_timeout_records_metrics() {
    check_pool_timeout("transcribe").await;
}

#[ignore = "requires the GigaAM model (~225 MB INT8); ~30s"]
#[tokio::test]
async fn test_sse_pool_timeout_records_metrics() {
    check_pool_timeout("transcribe/stream").await;
}
