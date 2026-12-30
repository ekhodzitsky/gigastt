use super::*;
use axum::body::{Body, to_bytes};
use axum::extract::{FromRequest, Multipart};
use axum::http::Request;
use axum::response::IntoResponse;

#[tokio::test]
async fn test_file_stream_tail_errors_never_emit_success() {
    for openai in [false, true] {
        for prior in [false, true] {
            for joiner in [false, true] {
                for panic in [false, true] {
                    let tmp = tempfile::tempdir().unwrap();
                    gigastt_core::test_support::write_rnnt_layout(tmp.path()).unwrap();
                    let factory =
                        gigastt_core::test_support::FailingStreamFactory::new(joiner, panic);
                    let engine = Arc::new(
                        gigastt_core::test_support::load_rnnt_engine_with_factory(
                            tmp.path(),
                            1,
                            Box::new(factory.clone()),
                        )
                        .unwrap(),
                    );
                    factory.arm(if prior { 2 } else { 1 });
                    let state = super::handlers::bare_state(engine.clone());
                    let wav = gigastt_core::test_support::pcm16_wav(
                        &vec![0; if prior { 17_600 } else { 1_600 }],
                        16_000,
                    );
                    let response = file_stream(state.clone(), wav, openai).await;
                    assert_eq!(response.status(), 200);
                    let body = failed_stream(response).await;
                    let expected = if panic {
                        "inference_panic"
                    } else {
                        "inference_error"
                    };
                    assert!(body.contains(expected), "{body}");
                    if prior {
                        assert!(body.contains("hi"), "{body}");
                    }
                    state.tracker.close();
                    state.tracker.wait().await;
                    assert_eq!(engine.pool_for_batch().available(), 1);
                }
            }
        }
    }
}

async fn failed_stream(response: axum::response::Response) -> String {
    let body = to_bytes(response.into_body(), 1_000_000);
    let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), body)
        .await
        .unwrap()
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(text.matches("\"type\":\"error\"").count(), 1, "{text}");
    assert!(!text.contains("\"type\":\"final\""), "{text}");
    assert!(!text.contains("transcript.text.done"), "{text}");
    assert!(!text.contains("[DONE]"), "{text}");
    text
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
async fn test_late_duration_limit_is_not_corrupt_audio() {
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
        assert_eq!(response.status(), 200);
        let text = failed_stream(response).await;
        let last = text.trim().lines().last().unwrap();
        let payload = last.strip_prefix("data: ").unwrap();
        let event: serde_json::Value = serde_json::from_str(payload).unwrap();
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
}
