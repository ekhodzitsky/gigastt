//! Graceful shutdown + session-cap tests for the gigastt server.
//!
//! Verifies that in-flight WebSocket sessions and SSE streams terminate cleanly
//! when the server receives a shutdown signal, rather than hanging forever, and
//! that long-running WS sessions are capped by wall-clock duration.
//!
//! All tests require the GigaAM ONNX model to be downloaded (~225 MB INT8).
//! Run with: `cargo test --test e2e_shutdown -- --ignored --test-threads=1`

mod common;

use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;

// ---------------------------------------------------------------------------
// 1. Shutdown during an active WebSocket session — liveness check
// ---------------------------------------------------------------------------

#[ignore]
#[tokio::test]
async fn test_shutdown_during_ws_session() {
    let model_dir = common::model_dir();
    let (port, shutdown) = common::start_server(&model_dir).await;

    // Connect and receive Ready
    let (mut sink, mut stream, _ready) = common::ws_connect(port).await;

    // Send 1 second of PCM16 silence at 48kHz to start a streaming session
    let silence = common::generate_pcm16_silence(1.0, 48000);
    sink.send(Message::Binary(silence.into())).await.unwrap();

    // Trigger server shutdown while the session is still open
    let _ = shutdown.send(());

    // The stream must terminate within 15 seconds — no hanging forever
    let result = tokio::time::timeout(Duration::from_secs(15), stream.next()).await;

    if let Err(_elapsed) = result {
        panic!("WebSocket stream did not terminate within 15s after server shutdown")
    }
}

// ---------------------------------------------------------------------------
// 2. Shutdown during an active SSE transcription stream — liveness check
// ---------------------------------------------------------------------------

#[ignore]
#[tokio::test]
async fn test_shutdown_during_sse_stream() {
    let model_dir = common::model_dir();
    let (port, shutdown) = common::start_server(&model_dir).await;

    // POST a long WAV so the SSE task is still running when we signal
    // shutdown. 440 Hz sine at 16 kHz does not produce transcript tokens —
    // so the stream may deliver no events at all. The assertion here is
    // purely about *clean termination*, not event delivery.
    let wav = common::generate_wav(60, 16000);

    let resp = tokio::time::timeout(Duration::from_secs(30), async {
        reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/transcribe/stream"))
            .body(wav)
            .send()
            .await
            .expect("POST /v1/transcribe/stream failed")
    })
    .await
    .expect("POST /v1/transcribe/stream timed out waiting for response headers");

    assert_eq!(
        resp.status(),
        200,
        "Expected 200 from /v1/transcribe/stream"
    );

    let mut bytes_stream = resp.bytes_stream();

    // Give the spawn_blocking task a beat to enter its inference loop so
    // the shutdown signal has something to cancel.
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Trigger server shutdown while the SSE stream is still open
    let _ = shutdown.send(());

    // The bytes stream must terminate within the default drain window (10 s)
    // plus a safety margin — no hanging forever.
    let start = tokio::time::Instant::now();
    loop {
        if start.elapsed() > Duration::from_secs(15) {
            panic!("SSE bytes_stream did not terminate within 15 s after server shutdown");
        }
        match tokio::time::timeout(Duration::from_secs(1), bytes_stream.next()).await {
            Ok(None) => break,
            Ok(Some(Err(_))) => break,
            Ok(Some(Ok(_))) => continue,
            Err(_) => continue,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. shutdown emits a Final frame + Close(1001) before socket EOF
// ---------------------------------------------------------------------------

#[ignore]
#[tokio::test]
async fn test_shutdown_ws_emits_final_and_close() {
    let model_dir = common::model_dir();
    // Use custom limits so the drain window is generous even on slow CI.
    let limits = gigastt::server::RuntimeLimits {
        shutdown_drain_secs: 10,
        ..Default::default()
    };
    let (port, shutdown) = common::start_server_with_limits(&model_dir, limits).await;

    let (mut sink, mut stream, _ready) = common::ws_connect(port).await;

    // Stream 0.5s of 440 Hz tone at 48 kHz so the encoder has something to process.
    let tone = common::generate_pcm16_tone(0.5, 48000, 440.0);
    sink.send(Message::Binary(tone.into())).await.unwrap();

    // Give the server a moment to start processing.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let _ = shutdown.send(());

    // Drain the socket; assert we see a Final and a Close(1001).
    let mut saw_final = false;
    let mut saw_close_1001 = false;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while tokio::time::Instant::now() < deadline {
        let next = tokio::time::timeout(Duration::from_secs(5), stream.next()).await;
        match next {
            Ok(Some(Ok(Message::Text(text)))) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text)
                    && v["type"] == "final"
                {
                    saw_final = true;
                }
            }
            Ok(Some(Ok(Message::Close(Some(CloseFrame { code, .. }))))) => {
                if u16::from(code) == 1001 {
                    saw_close_1001 = true;
                }
                break;
            }
            Ok(Some(Ok(Message::Close(None)))) => break,
            Ok(None) => break,
            Ok(Some(Err(_))) => break,
            Err(_) => break,
            _ => continue,
        }
    }

    assert!(
        saw_final,
        "Shutdown must emit a Final frame before closing the socket"
    );
    assert!(
        saw_close_1001,
        "Shutdown must close with status 1001 (Going Away)"
    );
}

// ---------------------------------------------------------------------------
// 4. SSE stream terminates cleanly within the drain window
// ---------------------------------------------------------------------------

#[ignore]
#[tokio::test]
async fn test_shutdown_sse_stream_terminates_cleanly() {
    let model_dir = common::model_dir();
    let limits = gigastt::server::RuntimeLimits {
        shutdown_drain_secs: 10,
        ..Default::default()
    };
    let (port, shutdown) = common::start_server_with_limits(&model_dir, limits).await;

    // 60 s WAV — long enough that the SSE task is still processing chunks
    // when we signal shutdown. 440 Hz sine doesn't produce transcript
    // tokens, so we don't rely on any SSE event ever arriving; we only
    // assert that the HTTP stream terminates within the drain window.
    let wav = common::generate_wav(60, 16000);

    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/v1/transcribe/stream"))
        .body(wav)
        .send()
        .await
        .expect("POST /v1/transcribe/stream failed");
    assert_eq!(resp.status(), 200);

    let mut bytes_stream = resp.bytes_stream();

    // Let the spawn_blocking task enter the inference loop.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let shutdown_instant = tokio::time::Instant::now();
    let _ = shutdown.send(());

    // Must terminate well inside the drain window (10 s). Allow a small
    // slack (15 s total) to cover cold-start jitter on CI runners.
    let start = tokio::time::Instant::now();
    let mut saw_end = false;
    while start.elapsed() < Duration::from_secs(15) {
        match tokio::time::timeout(Duration::from_secs(1), bytes_stream.next()).await {
            Ok(None) | Ok(Some(Err(_))) => {
                saw_end = true;
                break;
            }
            Ok(Some(Ok(_))) | Err(_) => continue,
        }
    }

    assert!(
        saw_end,
        "SSE bytes_stream must terminate after shutdown (observed elapsed: {:?})",
        shutdown_instant.elapsed()
    );
}

// ---------------------------------------------------------------------------
// 5. session duration cap fires even for a silence-streaming client
// ---------------------------------------------------------------------------

#[ignore]
#[tokio::test]
async fn test_max_session_duration_cap() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("gigastt=debug")
        .try_init();
    let model_dir = common::model_dir();
    let limits = gigastt::server::RuntimeLimits {
        max_session_secs: 3,
        ..Default::default()
    };
    let (port, _shutdown) = common::start_server_with_limits(&model_dir, limits).await;

    let (mut sink, mut stream, _ready) = common::ws_connect(port).await;

    // Silence streamer: 20 ms of silence every 250 ms for up to 15 s total.
    // Sending at 250 ms is slow enough that the server isn't buried in a
    // backlog of frames and the cap branch of the `select!` can preempt
    // between inferences. Each idle_timeout reset happens on every frame —
    // so *without* the session-duration cap the connection would live forever.
    let stream_task = tokio::spawn(async move {
        let chunk = common::generate_pcm16_silence(0.02, 48000);
        for _ in 0..60 {
            if sink
                .send(Message::Binary(chunk.clone().into()))
                .await
                .is_err()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    });

    // Within cap (3 s) + generous slack we expect the error frame + Close(1008).
    // Slack covers test boot (~500 ms model checkout) + up to 1 s tail for the
    // in-flight spawn_blocking inference that was running when the cap expired.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut saw_final = false;
    let mut saw_error_code = false;
    let mut saw_close_1008 = false;

    while tokio::time::Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let next = tokio::time::timeout(remaining, stream.next()).await;
        match next {
            Ok(Some(Ok(Message::Text(text)))) => {
                let v: serde_json::Value = serde_json::from_str(&text).unwrap();
                if v["type"] == "final" {
                    assert!(!saw_final, "duplicate final");
                    saw_final = true;
                } else if v["type"] == "error" {
                    assert!(saw_final, "missing final before session cap error");
                    assert_eq!(v["code"], "max_session_duration_exceeded");
                    saw_error_code = true;
                }
            }
            Ok(Some(Ok(Message::Close(Some(CloseFrame { code, .. }))))) => {
                saw_close_1008 = u16::from(code) == 1008;
                break;
            }
            Ok(Some(Ok(Message::Close(None)))) => break,
            Ok(None | Some(Err(_))) | Err(_) => break,
            _ => continue,
        }
    }

    stream_task.abort();
    let _ = stream_task.await;

    assert!(
        saw_error_code,
        "Session cap must emit Error with code=max_session_duration_exceeded"
    );
    assert!(
        saw_close_1008,
        "Session cap must close with status 1008 (Policy Violation)"
    );
}

// ---------------------------------------------------------------------------
// 6. shutdown while pool is saturated returns 503, not 500
// ---------------------------------------------------------------------------

/// Pool saturation + shutdown: occupy every triplet with a WebSocket session,
/// queue a waiter that's blocked in `pool.checkout()`, fire the
/// shutdown signal, and assert the waiter resolves to a 503 `pool_closed`
/// response — not the legacy 500 cascade caused by the
/// `.expect("Pool sender dropped")` panic.
#[ignore]
#[tokio::test]
async fn test_shutdown_during_pool_saturation_returns_503_not_500() {
    let model_dir = common::model_dir();
    let (port, shutdown) = common::start_server(&model_dir).await;

    let client = reqwest::Client::new();
    // WebSockets occupy the live inference pool without consuming upload
    // admission, so the REST waiter must reach pool checkout before shutdown.
    let model: serde_json::Value = client
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await
        .expect("model info request")
        .json()
        .await
        .expect("model info JSON");
    let pool_size = model["pool_size"].as_u64().expect("pool size") as usize;
    assert!(pool_size > 0);
    let mut occupiers = Vec::new();
    for _ in 0..pool_size {
        let (sink, stream, _ready) = common::ws_connect(port).await;
        occupiers.push((sink, stream));
    }

    // A REST upload can enter admission but must wait in `pool.checkout()`.
    let waiter_url = format!("http://127.0.0.1:{port}/v1/transcribe");
    let waiter_body = common::generate_wav(1, 16000);
    let mut waiter = tokio::spawn(async move {
        reqwest::Client::new()
            .post(&waiter_url)
            .body(waiter_body)
            .send()
            .await
    });

    // A premature response (including upload_busy) must not masquerade as a
    // pool-close result. Borrowing the handle preserves the queued request.
    assert!(
        tokio::time::timeout(Duration::from_millis(500), &mut waiter)
            .await
            .is_err(),
        "REST waiter must remain pending on the occupied pool before shutdown"
    );

    // Trigger shutdown. The pool's `close()` should wake the waiter with
    // `PoolError::Closed`, which the REST handler turns into 503 + body
    // `{"code":"pool_closed"}`.
    let _ = shutdown.send(());

    // The waiter must resolve within 10 s — anything longer means the pool
    // close didn't propagate through the checkout future.
    let resp = tokio::time::timeout(Duration::from_secs(10), waiter)
        .await
        .expect("waiter did not resolve within 10s after shutdown")
        .expect("waiter task panicked");

    let resp = resp.expect("waiter request failed before reaching the server");
    assert_eq!(
        resp.status().as_u16(),
        503,
        "shutdown during pool saturation must return 503, not 500"
    );
    let body_text = resp.text().await.expect("read body");
    let body: serde_json::Value = serde_json::from_str(&body_text).expect("invalid JSON body");
    assert_eq!(body["code"], "pool_closed");

    drop(occupiers);
}

// ---------------------------------------------------------------------------
// 7. clean shutdown releases the listener (drain path completes)
// ---------------------------------------------------------------------------

/// An idle server shut down via the oneshot must run the full graceful-drain
/// path: cancel the token, close the pools, let `axum::serve` return, then
/// drain the tracker and release the TCP listener. We observe completion
/// externally by polling `/health` until it stops answering — the socket only
/// frees once `run_with_config_listener` returns, which is the post-`serve`
/// drain code at the end of the function.
#[ignore]
#[tokio::test]
async fn test_clean_shutdown_releases_listener() {
    let model_dir = common::model_dir();
    // Tiny drain window so an idle server (no in-flight WS/SSE tasks) finishes
    // the drain promptly.
    let limits = gigastt::server::RuntimeLimits {
        shutdown_drain_secs: 1,
        ..Default::default()
    };
    let (port, shutdown) = common::start_server_with_limits(&model_dir, limits).await;

    // Sanity: the server is serving before we signal shutdown.
    let client = reqwest::Client::new();
    let pre = client
        .get(format!("http://127.0.0.1:{port}/health"))
        .send()
        .await
        .expect("GET /health before shutdown failed");
    assert_eq!(pre.status(), 200);

    let _ = shutdown.send(());

    // Poll until /health stops answering — proves the listener was released
    // after the drain path ran. Generous deadline to cover the drain window
    // plus teardown jitter on slow CI.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut listener_released = false;
    while tokio::time::Instant::now() < deadline {
        match client
            .get(format!("http://127.0.0.1:{port}/health"))
            .timeout(Duration::from_secs(1))
            .send()
            .await
        {
            Err(_) => {
                listener_released = true;
                break;
            }
            Ok(_) => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
    assert!(
        listener_released,
        "clean shutdown must release the listener (drain path must complete)"
    );
}

// ---------------------------------------------------------------------------
// 8. shutdown closes the RELOADED engine's pools, not the boot engine's
// ---------------------------------------------------------------------------

/// Guards the hot-reload shutdown invariant: after a model reload swaps in a new
/// engine, a subsequent shutdown must close the *live* engine's pools so waiters
/// parked on the new pool wake with `PoolError::Closed` (503 `pool_closed`). If
/// shutdown closed a pre-swap snapshot instead, this waiter would hang and the
/// 10 s timeout below would fire.
#[ignore]
#[tokio::test]
async fn test_shutdown_after_reload_closes_new_engine_pool() {
    let model_dir = common::model_dir();
    let (port, shutdown) = common::start_server_reloadable(&model_dir, &model_dir).await;
    let client = reqwest::Client::new();

    // Swap the engine BEFORE saturating, so the pool the waiter parks on belongs
    // to the reloaded engine — not the one captured at boot.
    let reload = client
        .post(format!("http://127.0.0.1:{port}/v1/admin/reload"))
        .send()
        .await
        .expect("reload request failed");
    assert_eq!(reload.status(), 200, "reload should succeed");

    // WebSockets occupy the live inference pool without consuming upload
    // admission, so the REST waiter must reach pool checkout before shutdown.
    let model: serde_json::Value = client
        .get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await
        .expect("model info request")
        .json()
        .await
        .expect("model info JSON");
    let pool_size = model["pool_size"].as_u64().expect("pool size") as usize;
    assert!(pool_size > 0);
    let mut occupiers = Vec::new();
    for _ in 0..pool_size {
        let (sink, stream, _ready) = common::ws_connect(port).await;
        occupiers.push((sink, stream));
    }

    // A waiter blocked inside the new pool's `checkout()`.
    let waiter_url = format!("http://127.0.0.1:{port}/v1/transcribe");
    let waiter_body = common::generate_wav(1, 16000);
    let mut waiter = tokio::spawn(async move {
        reqwest::Client::new()
            .post(&waiter_url)
            .body(waiter_body)
            .send()
            .await
    });
    assert!(
        tokio::time::timeout(Duration::from_millis(500), &mut waiter)
            .await
            .is_err(),
        "REST waiter must remain pending on the reloaded pool before shutdown"
    );

    // Shutdown must close the reloaded engine's pools.
    let _ = shutdown.send(());

    let resp = tokio::time::timeout(Duration::from_secs(10), waiter)
        .await
        .expect("waiter did not resolve within 10s — shutdown closed the wrong engine's pool")
        .expect("waiter task panicked");
    let resp = resp.expect("waiter request failed before reaching the server");
    assert_eq!(
        resp.status().as_u16(),
        503,
        "waiter on the reloaded engine's pool must get 503 on shutdown"
    );
    let body_text = resp.text().await.expect("read body");
    let body: serde_json::Value = serde_json::from_str(&body_text).expect("invalid JSON body");
    assert_eq!(body["code"], "pool_closed");

    drop(occupiers);
}
