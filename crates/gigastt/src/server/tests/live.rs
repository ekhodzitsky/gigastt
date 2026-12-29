//! In-process server + mock engine: WS / REST / OpenAI without the INT8 model.

use super::mock_engine;
use crate::server::{ServerConfig, run_with_config_listener};
use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

async fn spawn_mock_server() -> (u16, tokio::sync::oneshot::Sender<()>, tempfile::TempDir) {
    let (engine, tmp) = mock_engine();
    let (port, shutdown_tx, server) = start_ws_server(engine).await;
    for _ in 0..100 {
        if server.is_finished() {
            panic!("mock server exited before readiness: {:?}", server.await);
        }
        if reqwest::get(format!("http://127.0.0.1:{port}/health"))
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
        {
            return (port, shutdown_tx, tmp);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("mock server did not become ready on port {port}");
}

#[tokio::test]
async fn test_live_ws_invalid_commit_policy_keeps_session_usable() {
    let (port, shutdown, _tmp) = spawn_mock_server().await;
    let (ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
        .await
        .unwrap();
    let (mut sink, mut stream) = ws.split();
    assert_eq!(next_json(&mut stream).await["type"], "ready");
    let both_invalid = r#"{"type":"configure","endpoint_silence_ms":0,"commit_policy":"unknown"}"#;
    let bad_policy = r#"{"type":"configure","commit_policy":"unknown"}"#;
    for (request, expected) in [
        (both_invalid, "invalid_endpoint_silence_ms"),
        (bad_policy, "invalid_commit_policy"),
    ] {
        sink.send(Message::Text(request.into())).await.unwrap();
        let error = next_json(&mut stream).await;
        assert_eq!(error["type"], "error");
        assert_eq!(error["code"], expected);
    }
    sink.send(Message::Text(r#"{"type":"stop"}"#.into()))
        .await
        .unwrap();
    let final_ = next_json(&mut stream).await;
    assert_eq!(final_["type"], "final");
    assert_eq!(final_["committed"], "");
    assert_eq!(final_["tentative"], "");
    let _ = shutdown.send(());
}

#[tokio::test]
async fn test_live_health_and_openai_transcriptions() {
    let (port, shutdown, _tmp) = spawn_mock_server().await;
    let health: serde_json::Value = reqwest::get(format!("http://127.0.0.1:{port}/health"))
        .await
        .expect("health")
        .json()
        .await
        .expect("json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["variant"], "rnnt");

    let wav = gigastt_core::test_support::pcm16_wav(&[0i16; 1600], 16_000);
    let form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(wav)
            .file_name("silence.wav")
            .mime_str("audio/wav")
            .expect("mime"),
    );
    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/v1/audio/transcriptions"))
        .multipart(form)
        .send()
        .await
        .expect("openai");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: serde_json::Value = resp.json().await.expect("openai json");
    assert!(body.get("text").is_some(), "openai json has text: {body}");

    let _ = shutdown.send(());
}

#[tokio::test]
async fn test_live_ws_ready_audio_stop_final() {
    let (port, shutdown, _tmp) = spawn_mock_server().await;
    let (ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
        .await
        .expect("ws connect");
    let (mut sink, mut stream) = ws.split();

    let ready = next_json(&mut stream).await;
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["version"], "1.3");
    assert_eq!(ready["min_protocol_version"], "1.0");

    sink.send(Message::Text(
        serde_json::json!({"type": "configure", "sample_rate": 16000})
            .to_string()
            .into(),
    ))
    .await
    .expect("configure");

    let mut pcm = Vec::with_capacity(320 * 2);
    for _ in 0..320 {
        pcm.extend_from_slice(&0i16.to_le_bytes());
    }
    sink.send(Message::Binary(pcm.into())).await.expect("audio");
    sink.send(Message::Text(
        serde_json::json!({"type": "stop"}).to_string().into(),
    ))
    .await
    .expect("stop");

    let mut saw_final = false;
    for _ in 0..8 {
        let v = next_json(&mut stream).await;
        match v["type"].as_str() {
            Some("partial") => continue,
            Some("final") => {
                assert!(v["text"].is_string());
                saw_final = true;
                break;
            }
            other => panic!("unexpected ws message type {other:?}: {v}"),
        }
    }
    assert!(saw_final, "stop must produce a final");
    let _ = shutdown.send(());
}

#[tokio::test]
async fn test_live_ws_invalid_sample_rate_is_rejected() {
    let (port, shutdown, _tmp) = spawn_mock_server().await;
    let (ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
        .await
        .expect("ws connect");
    let (mut sink, mut stream) = ws.split();
    let ready = next_json(&mut stream).await;
    assert_eq!(ready["type"], "ready");

    sink.send(Message::Text(
        serde_json::json!({"type": "configure", "sample_rate": 12345})
            .to_string()
            .into(),
    ))
    .await
    .expect("configure");

    let err = next_json(&mut stream).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["code"], "invalid_sample_rate");
    let _ = shutdown.send(());
}

async fn next_json<S>(stream: &mut S) -> serde_json::Value
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let msg = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("timeout")
        .expect("eof")
        .expect("ws err");
    assert!(msg.is_text(), "expected a JSON text frame");
    let text = msg.into_text().expect("text");
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("json: {text}"))
}

async fn start_ws_server(
    engine: gigastt_core::inference::Engine,
) -> (
    u16,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let serve = run_with_config_listener(engine, ServerConfig::local(port), Some(rx), listener);
    (port, tx, tokio::spawn(serve))
}

#[tokio::test]
async fn test_mixed_configure_errors_keep_wire_order_and_allow_replacement() {
    let (engine, _dir) = mock_engine();
    let (port, tx, server) = start_ws_server(engine).await;
    let url = format!("ws://127.0.0.1:{port}/v1/ws");
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        let bad = r#"{"type":"configure","sample_rate":7000,"endpoint_mode":"bad","min_silence_ms":800}"#;
        let good = r#"{"type":"configure","sample_rate":16000,"endpoint_mode":"manual","commit_policy":"auto"}"#;
        ws.send(Message::text(bad)).await.unwrap();
        ws.send(Message::text(good)).await.unwrap();
        ws.send(Message::Binary(vec![0].into())).await.unwrap();
        ws.send(Message::text(bad)).await.unwrap();
        ws.send(Message::text(r#"{"type":"stop"}"#)).await.unwrap();
        for expected in ["ready", "invalid_sample_rate", "invalid_endpoint_mode", "configure_too_late", "final"] {
            let value = next_json(&mut ws).await;
            assert_eq!(value.get("code").unwrap_or(&value["type"]), expected);
        }
        let Message::Close(Some(frame)) = ws.next().await.unwrap().unwrap() else {
            panic!("expected a single Final followed by Close");
        };
        assert_eq!(u16::from(frame.code), 1000);
        tx.send(()).unwrap();
        server.await.unwrap().unwrap();
    }).await.unwrap();
}

#[tokio::test]
async fn test_live_ws_tail_error_preserves_partial_without_final() {
    for prior in [false, true] {
        for joiner in [false, true] {
            for panic in [false, true] {
                let tmp = tempfile::tempdir().unwrap();
                gigastt_core::test_support::write_rnnt_layout(tmp.path()).unwrap();
                let factory = gigastt_core::test_support::FailingStreamFactory::new(joiner, panic);
                let engine = gigastt_core::test_support::load_rnnt_engine_with_factory(
                    tmp.path(),
                    1,
                    Box::new(factory.clone()),
                )
                .unwrap();
                let (port, shutdown_tx, server) = start_ws_server(engine).await;
                let (mut ws, _) =
                    tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
                        .await
                        .unwrap();
                assert_eq!(next_json(&mut ws).await["type"], "ready");
                factory.arm(if prior { 2 } else { 1 });
                ws.send(Message::text(r#"{"type":"configure","sample_rate":16000}"#))
                    .await
                    .unwrap();
                if prior {
                    ws.send(Message::Binary(vec![0; 32_000].into()))
                        .await
                        .unwrap();
                }
                ws.send(Message::Binary(vec![0; 3_200].into()))
                    .await
                    .unwrap();
                ws.send(Message::text(r#"{"type":"stop"}"#)).await.unwrap();
                let mut saw_error = false;
                let mut saw_partial = false;
                loop {
                    match tokio::time::timeout(Duration::from_secs(5), ws.next())
                        .await
                        .unwrap()
                        .unwrap()
                        .unwrap()
                    {
                        Message::Text(text) => {
                            let json: serde_json::Value = serde_json::from_str(&text).unwrap();
                            match json["type"].as_str() {
                                Some("partial") => {
                                    saw_partial = true;
                                    assert!(json["text"].as_str().unwrap().contains("hi"));
                                }
                                Some("error") => {
                                    saw_error = true;
                                    assert_eq!(
                                        json["code"],
                                        if panic {
                                            "inference_panic"
                                        } else {
                                            "inference_error"
                                        }
                                    );
                                }
                                other => panic!("unexpected tail response {other:?}: {json}"),
                            }
                        }
                        Message::Close(frame) => {
                            assert_eq!(u16::from(frame.unwrap().code), 1011);
                            break;
                        }
                        other => panic!("unexpected frame: {other:?}"),
                    }
                }
                assert!(saw_error);
                assert_eq!(saw_partial, prior);
                let _ = shutdown_tx.send(());
                server.await.unwrap().unwrap();
            }
        }
    }
}

#[tokio::test]
async fn test_live_ws_endpoint_duration_validation_and_legacy_versions() {
    let (port, shutdown, _tmp) = spawn_mock_server().await;
    for version in ["1.0", "1.1", "1.2", "1.3"] {
        let (ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
            .await
            .unwrap();
        let (mut sink, mut stream) = ws.split();
        assert_eq!(next_json(&mut stream).await["type"], "ready");
        for ms in [0, 39, 2001, u32::MAX] {
            sink.send(Message::Text(serde_json::json!({"type":"configure","protocol_version":version,"endpoint_silence_ms":ms}).to_string().into())).await.unwrap();
            assert_eq!(
                next_json(&mut stream).await["code"],
                "invalid_endpoint_silence_ms"
            );
        }
        sink.send(Message::Text(serde_json::json!({"type":"configure","protocol_version":version,"endpoint_silence_ms":1500}).to_string().into())).await.unwrap();
        sink.send(Message::Text(
            serde_json::json!({"type":"stop"}).to_string().into(),
        ))
        .await
        .unwrap();
        assert_eq!(next_json(&mut stream).await["type"], "final");
    }
    let _ = shutdown.send(());
}

async fn assert_successful_stop_closes_normally(with_audio: bool) {
    let tmp = tempfile::tempdir().unwrap();
    gigastt_core::test_support::write_rnnt_layout(tmp.path()).unwrap();
    // Unarmed scripted factory emits a nonblank token without real inference.
    let factory = gigastt_core::test_support::FailingStreamFactory::new(false, false);
    let engine =
        gigastt_core::test_support::load_rnnt_engine_with_factory(tmp.path(), 1, Box::new(factory))
            .unwrap();
    let (port, shutdown, server) = start_ws_server(engine).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/v1/ws"))
            .await
            .unwrap();
        let ready = next_json(&mut ws).await;
        assert_eq!(ready["type"], "ready");
        assert_eq!(ready["version"], "1.3");
        assert_eq!(ready["min_protocol_version"], "1.0");
        if with_audio {
            ws.send(Message::Text(
                serde_json::json!({"type":"configure","sample_rate":16000,"endpoint_mode":"manual","punctuation":false,"itn":false,"commit_policy":"on_finalize"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let pcm: Vec<u8> = (0..3200).flat_map(|_| 1000_i16.to_le_bytes()).collect();
            ws.send(Message::Binary(pcm.into())).await.unwrap();
        }
        ws.send(Message::Text(r#"{"type":"stop"}"#.into())).await.unwrap();
        let mut final_ = next_json(&mut ws).await;
        for _ in 0..8 {
            if final_["type"] != "partial" {
                break;
            }
            final_ = next_json(&mut ws).await;
        }
        assert_eq!(final_["type"], "final");
        assert_eq!(final_["endpoint_reason"], "stop");
        if with_audio {
            assert!(final_["text"].as_str().unwrap().contains("hi"));
            assert!(!final_["words"].as_array().unwrap().is_empty());
        } else {
            assert_eq!(final_["text"], "");
            assert!(final_["words"].as_array().unwrap().is_empty());
        }
        // A Final followed by EOF/1006 is not a successful close handshake.
        // Any extra transcript here also violates the terminal Stop contract.
        let next = ws.next().await;
        match next {
            Some(Ok(Message::Close(Some(frame)))) => assert_eq!(u16::from(frame.code), 1000),
            other => panic!("expected normal Close after Stop Final, got {other:?}"),
        }
        let response = reqwest::get(format!("http://127.0.0.1:{port}/ready")).await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let ready: serde_json::Value = response.json().await.unwrap();
        assert_eq!(ready["pool_available"], 1);
    })
    .await
    .expect("bounded websocket Stop lifecycle");

    shutdown.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("bounded server shutdown")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn test_live_ws_successful_stop_empty_sends_normal_close() {
    assert_successful_stop_closes_normally(false).await;
}

#[tokio::test]
async fn test_live_ws_successful_stop_audio_sends_normal_close() {
    assert_successful_stop_closes_normally(true).await;
}
