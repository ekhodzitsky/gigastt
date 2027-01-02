use super::*;
use axum::body::{Body, to_bytes};
use axum::extract::{FromRequest, Multipart};
use axum::http::Request;
use axum::response::IntoResponse;

#[tokio::test]
async fn test_file_stream_tail_errors_never_emit_success() -> anyhow::Result<()> {
    use gigastt_core::test_support as mock;
    for openai in [false, true] {
        for (window, samples) in [(1, 1_600), (2, 17_600)] {
            for joiner in [false, true] {
                for (panic, code) in [(true, "inference_panic"), (false, "inference_error")] {
                    let tmp = tempfile::tempdir()?;
                    mock::write_rnnt_layout(tmp.path())?;
                    let factory = mock::FailingStreamFactory::new(joiner, panic);
                    let sessions = Box::new(factory.clone());
                    let engine = mock::load_rnnt_engine_with_factory(tmp.path(), 1, sessions)?;
                    let engine = Arc::new(engine);
                    factory.arm(window);
                    let state = super::handlers::bare_state(engine.clone());
                    let wav = mock::pcm16_wav(&vec![0; samples], 16_000);
                    let response = file_stream(state.clone(), wav, openai).await;
                    let error = failed_stream(response, openai, window == 2).await?;
                    assert_eq!(error["code"], code);
                    state.tracker.close();
                    tokio::time::timeout(std::time::Duration::from_secs(5), state.tracker.wait())
                        .await?;
                    assert_eq!(engine.pool_for_batch().available(), 1);
                }
            }
        }
    }
    Ok(())
}

async fn failed_stream(
    response: axum::response::Response,
    openai: bool,
    prior: bool,
) -> anyhow::Result<serde_json::Value> {
    assert_eq!(response.status(), 200);
    let body = to_bytes(response.into_body(), 1_000_000);
    let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), body).await??;
    let text = std::str::from_utf8(&bytes)?;
    assert!(!text.contains("[DONE]"), "{text}");
    let mut events: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .map(serde_json::from_str)
        .collect::<serde_json::Result<_>>()?;
    let last = events
        .pop()
        .ok_or_else(|| anyhow::anyhow!("missing terminal error"))?;
    assert_eq!(last["type"], "error", "{text}");
    let (partial, key) = if openai {
        ("transcript.text.delta", "delta")
    } else {
        ("partial", "text")
    };
    assert!(events.iter().all(|e| e["type"] == partial), "{text}");
    if prior {
        let mut texts = events.iter().filter_map(|e| e[key].as_str());
        assert!(texts.any(|s| s.contains("hi")), "{text}");
    }
    Ok(last)
}

pub(super) async fn file_stream(
    state: Arc<AppState>,
    audio: Vec<u8>,
    openai: bool,
) -> axum::response::Response {
    if !openai {
        return transcribe_stream(State(state), Query(Default::default()), audio.into())
            .await
            .into_response();
    }
    let mut body = b"--test\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n".to_vec();
    body.extend(audio);
    body.extend(b"\r\n--test--\r\n");
    let request = Request::post("/")
        .header("content-type", "multipart/form-data; boundary=test")
        .body(Body::from(body))
        .unwrap();
    let multipart = Multipart::from_request(request, &()).await.unwrap();
    openai_transcriptions(State(state), multipart)
        .await
        .into_response()
}

#[tokio::test]
async fn test_late_duration_limit_is_not_corrupt_audio() -> anyhow::Result<()> {
    // FFmpeg FLAC from two 16 kHz mono silence frames of 16000 samples.
    // STREAMINFO declares no total samples, so the second frame trips the limit.
    let mut flac = b"fLaC\x80\0\0\x22\x3e\x80\x3e\x80\0\0\0\0\x7d\x15\x03\xe8\0\xf0".to_vec();
    flac.resize(42, 0);
    flac.extend(b"\xff\xf8\x75\x08\0\x3e\x7f\xa2\0\0\0\x01\xbf");
    flac.extend(b"\xff\xf8\x75\x08\x01\x3e\x7f\xc9\0\0\0\x9c\xbe");
    let state = super::handlers::bare_state(fresh_engine());
    state.limits.store(Arc::new(RuntimeLimits {
        max_audio_secs: 1,
        ..Default::default()
    }));
    for openai in [false, true] {
        let response = file_stream(state.clone(), flac.clone(), openai).await;
        let event = failed_stream(response, openai, false).await?;
        assert_eq!(event["code"], "audio_too_long");
        assert_eq!(
            event["message"],
            "Audio exceeds the configured duration limit."
        );
        // The same audio with an explicit STREAMINFO sample count fails before SSE opens.
        let mut known = flac.clone();
        known[24..26].copy_from_slice(&32_000u16.to_be_bytes());
        let rejected = file_stream(state.clone(), known, openai).await;
        assert_eq!(rejected.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
    Ok(())
}
