//! Exercise VAD metadata, validation and all supported file entry points.
use super::*;

pub(super) fn decoder(calls: Arc<AtomicUsize>) -> NativeRun {
    Arc::new(move |body, limit, _, abort| {
        calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(limit, Some(75.0));
        assert!(!abort.load(Ordering::Relaxed));
        if body == Bytes::from_static(b"too long") {
            return Err(GigasttError::AudioTooLong {
                observed_secs: 76.0,
                limit_secs: 75.0,
            });
        }
        assert_eq!(body, Bytes::from_static(b"fixture"));
        Ok(TranscribeResult {
            text: "speech".into(),
            words: vec![],
            duration_s: 46.0,
            confidence: None,
        })
    })
}

pub(super) async fn check_metadata(server: &TestServer) {
    for route in ["/health", "/v1/models"] {
        let metadata: serde_json::Value = server
            .client
            .get(server.url(route))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            metadata["file_vad"],
            json!({"type":"gigaam", "max_audio_seconds":75.0})
        );
        assert_eq!(metadata["variant"], "gigaam-v4-rnnt-raw-fp32");
        assert_eq!(metadata["streaming"], false);
    }
}

fn openai() -> reqwest::multipart::Form {
    reqwest::multipart::Form::new()
        .text("model", "gigaam-v4-rnnt-raw-fp32")
        .part(
            "file",
            reqwest::multipart::Part::text("fixture").file_name("fixture.wav"),
        )
}

pub(super) async fn reject_overrides(server: &TestServer) {
    for route in ["/v1/transcribe", "/v1/transcribe/stream", "/v1/jobs"] {
        let response = server
            .post(&format!("{route}?vad=false"))
            .body("fixture")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap()["code"],
            "unsupported_v4_option"
        );
    }
    let response = server
        .post("/v1/audio/transcriptions?vad=false")
        .multipart(openai())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

pub(super) async fn check_transcription(server: &TestServer) {
    let response = server
        .post("/v1/transcribe")
        .body("too long")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["code"],
        "audio_too_long"
    );
    let result: serde_json::Value = server
        .post("/v1/transcribe")
        .body("fixture")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(result["text"], "speech");
    assert_eq!(result["duration"], 46.0);
}

pub(super) async fn check_stream(server: &TestServer) {
    let events = server
        .post("/v1/transcribe/stream")
        .body("fixture")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let payloads: Vec<_> = events
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert_eq!(payloads.len(), 1);
    let event: serde_json::Value = serde_json::from_str(payloads[0]).unwrap();
    assert_eq!(event["type"], "final");
    assert_eq!(event["text"], "speech");
}

pub(super) async fn check_openai(server: &TestServer) {
    let result: serde_json::Value = server
        .post("/v1/audio/transcriptions")
        .multipart(openai())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(result["text"], "speech");
}

pub(super) async fn check_job(server: &TestServer) {
    let submitted = server
        .post("/v1/jobs")
        .body("fixture")
        .send()
        .await
        .unwrap();
    assert_eq!(submitted.status(), StatusCode::ACCEPTED);
    let job: serde_json::Value = submitted.json().await.unwrap();
    let result_url = server.url(&format!(
        "/v1/jobs/{}/result",
        job["job_id"].as_str().unwrap()
    ));
    let result: serde_json::Value = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let response = server.client.get(&result_url).send().await.unwrap();
            if response.status() == StatusCode::OK {
                break response.json().await.unwrap();
            }
            assert_eq!(response.status(), StatusCode::CONFLICT);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(result["text"], "speech");
    assert_eq!(result["duration"], 46.0);
}
