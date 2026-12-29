//! End-to-end tests for the asynchronous `/v1/jobs` API.
//!
//! All tests require the GigaAM model to be downloaded (~225 MB INT8).
//! Run with: `cargo test --test e2e_jobs -- --ignored --test-threads=1`

mod common;

use futures_util::StreamExt;
use std::time::Duration;

async fn accepted_job_id(response: reqwest::Response) -> String {
    #[derive(serde::Deserialize)]
    struct Submission {
        job_id: String,
        status: String,
    }

    assert_eq!(response.status(), 202);
    let text = response.text().await.expect("submit response body");
    let submission: Submission = serde_json::from_str(&text).expect("valid job submission");
    assert_eq!(submission.status, "queued");
    submission.job_id
}

#[ignore = "requires model"]
#[tokio::test]
async fn test_job_cancel_processing_keeps_readable_partial() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let clip = gigastt::inference::audio::decode_audio_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/golos_00.wav"
    ))
    .unwrap();
    let audio = clip.repeat(50);
    let body = gigastt::inference::audio::encode_wav_pcm16(&audio, 16000);
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/jobs"))
        .body(body)
        .send()
        .await
        .unwrap();
    let id = accepted_job_id(response).await;
    let url = format!("http://127.0.0.1:{port}/v1/jobs/{id}");
    let first_word = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let status: serde_json::Value =
                client.get(&url).send().await.unwrap().json().await.unwrap();
            assert!(
                !matches!(status["status"].as_str(), Some("done" | "failed")),
                "job ended before cancellation: {status}"
            );
            if let Some(text) = status["partial"]["text"].as_str()
                && let Some(word) = text.split_whitespace().next()
            {
                break word.to_owned();
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("processing job must publish a nonempty partial");
    assert_eq!(client.delete(&url).send().await.unwrap().status(), 204);
    // A subsequent transcription shares the only triplet: success verifies
    // that the cancelled decode relinquished it without finishing the file.
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/transcribe"))
        .body(common::generate_wav(1, 16000))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let status: serde_json::Value = client.get(&url).send().await.unwrap().json().await.unwrap();
    assert_eq!(status["status"], "cancelled");
    assert!(
        status["partial"]["text"]
            .as_str()
            .unwrap()
            .starts_with(&first_word)
    );
    assert_eq!(status["partial"]["is_final"], false);
    assert_eq!(
        client
            .get(format!("{url}/result"))
            .send()
            .await
            .unwrap()
            .status(),
        409
    );
    let _ = shutdown.send(());
}

/// POST /v1/jobs returns 404 when the feature is not enabled.
#[ignore = "requires model"]
#[tokio::test]
async fn test_jobs_disabled_returns_404() {
    let (port, shutdown) = common::start_server(&common::model_dir()).await;

    let resp = tokio::time::timeout(Duration::from_secs(10), async {
        reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/jobs"))
            .body(common::generate_wav(1, 16000))
            .send()
            .await
            .expect("POST /v1/jobs failed")
    })
    .await
    .expect("POST /v1/jobs timed out");

    assert_eq!(resp.status(), 404);
    let _ = shutdown.send(());
}

async fn wait_for_job(client: &reqwest::Client, url: &str, polls: usize) -> serde_json::Value {
    for _ in 0..polls {
        let response = client.get(url).send().await.expect("GET job status");
        assert_eq!(response.status(), 200);
        let status: serde_json::Value = response.json().await.expect("job status JSON");
        if matches!(
            status["status"].as_str(),
            Some("done" | "failed" | "cancelled")
        ) {
            return status;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    panic!("job did not finish after {polls} polls")
}

/// Full happy path: submit a short WAV, poll until done, then fetch the result.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_submit_poll_done_result() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let result = run_job_to_result(port, "", common::generate_wav(2, 16000), 120).await;
    assert!(result["text"].is_string(), "missing text: {result}");

    let _ = shutdown.send(());
}

/// Cancelling a queued job lets a synchronous `/v1/transcribe` run immediately.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_cancel_queued_frees_pool() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = reqwest::Client::new();

    // Submit a long WAV so the job stays queued for a moment.
    let submit = client
        .post(format!("http://127.0.0.1:{port}/v1/jobs"))
        .body(common::generate_wav(30, 16000))
        .send()
        .await
        .expect("POST /v1/jobs failed");
    let job_id = accepted_job_id(submit).await;

    // Cancel immediately while still queued.
    let cancel = client
        .delete(format!("http://127.0.0.1:{port}/v1/jobs/{job_id}"))
        .send()
        .await
        .expect("DELETE /v1/jobs/{id} failed");
    assert_eq!(cancel.status(), 204);

    // Synchronous transcription should succeed without waiting for the cancelled job.
    let sync = tokio::time::timeout(Duration::from_secs(30), async {
        client
            .post(format!("http://127.0.0.1:{port}/v1/transcribe"))
            .body(common::generate_wav(1, 16000))
            .send()
            .await
            .expect("POST /v1/transcribe failed")
    })
    .await
    .expect("POST /v1/transcribe timed out");

    assert_eq!(sync.status(), 200);

    let _ = shutdown.send(());
}

/// SSE event stream emits progress and a terminal done event.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_sse_events() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = reqwest::Client::new();

    let submit = client
        .post(format!("http://127.0.0.1:{port}/v1/jobs"))
        .body(common::generate_wav(10, 16000))
        .send()
        .await
        .expect("POST /v1/jobs failed");
    let job_id = accepted_job_id(submit).await;

    // Connect to the SSE stream before the job finishes.
    let resp = client
        .get(format!("http://127.0.0.1:{port}/v1/jobs/{job_id}/events"))
        .send()
        .await
        .expect("GET /v1/jobs/{id}/events failed");
    assert_eq!(resp.status(), 200);

    let mut stream = resp.bytes_stream();
    let mut saw_progress = false;
    let mut saw_done = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);

    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_secs(1), stream.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk);
                for line in text.lines() {
                    let line = line.trim();
                    if let Some(data) = line.strip_prefix("data:") {
                        let data = data.trim();
                        if data.is_empty() {
                            continue;
                        }
                        let event: serde_json::Value =
                            serde_json::from_str(data).expect("SSE data should be JSON");
                        if event["type"] == "progress" {
                            saw_progress = true;
                        } else if event["type"] == "done" {
                            saw_done = true;
                        }
                    }
                }
            }
            Ok(Some(Err(e))) => panic!("SSE stream error: {e}"),
            Ok(None) => break,
            Err(_) => {}
        }
        if saw_done {
            break;
        }
    }

    assert!(saw_progress, "should receive at least one progress event");
    assert!(saw_done, "should receive a terminal done event");

    let _ = shutdown.send(());
}

/// A job with invalid audio eventually fails with a sanitized, client-safe error.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_invalid_audio_fails_with_sanitized_error() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = reqwest::Client::new();

    let submit = client
        .post(format!("http://127.0.0.1:{port}/v1/jobs"))
        .body(b"not-a-wav-file".to_vec())
        .send()
        .await
        .expect("POST /v1/jobs failed");
    let job_id = accepted_job_id(submit).await;

    let url = format!("http://127.0.0.1:{port}/v1/jobs/{job_id}");
    let final_status = wait_for_job(&client, &url, 60).await;

    assert_eq!(final_status["status"], "failed");
    assert!(
        final_status["error"].as_str().unwrap().contains("decode"),
        "error should be sanitized for clients: {final_status:?}"
    );

    let _ = shutdown.send(());
}

/// Submit → poll → fetch the result, returning the parsed result body.
async fn run_job_to_result(
    port: u16,
    query: &str,
    audio: Vec<u8>,
    polls: usize,
) -> serde_json::Value {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let submit = client
        .post(format!("http://127.0.0.1:{port}/v1/jobs{query}"))
        .body(audio)
        .send()
        .await
        .expect("POST /v1/jobs failed");
    let job_id = accepted_job_id(submit).await;

    let url = format!("http://127.0.0.1:{port}/v1/jobs/{job_id}");
    let status = wait_for_job(&client, &url, polls).await;
    assert_eq!(status["status"], "done", "{status}");
    assert_eq!(status["percent"], 100, "{status}");

    let result = client
        .get(format!("{url}/result"))
        .send()
        .await
        .expect("GET result failed");
    assert_eq!(result.status(), 200);
    serde_json::from_str(&result.text().await.expect("result text")).expect("result JSON")
}

#[ignore = "requires model"]
#[tokio::test]
async fn test_job_raw_telephony_matches_rest() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/telephony");
    for (file, codec, rate) in [
        ("speech.ulaw", "pcmu", 8000),
        ("speech.alaw", "pcma", 8000),
        ("speech.g722", "g722", 8000),
        ("speech.g722", "g722", 16000),
    ] {
        let audio = std::fs::read(dir.join(file)).unwrap();
        let query = format!("?codec={codec}&sample_rate={rate}");
        let rest = client
            .post(format!("http://127.0.0.1:{port}/v1/transcribe{query}"))
            .body(audio.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(rest.status(), 200, "{query}");
        let expected: serde_json::Value = rest.json().await.unwrap();
        let result = run_job_to_result(port, &query, audio, 120).await;
        assert_eq!(result, expected, "{query}");
    }
    let _ = shutdown.send(());
}

/// A job submitted with `?diarization=true` against a server that has no speaker
/// model must say why on the result, instead of answering 200 with every speaker
/// field empty and no explanation — the same notice the synchronous endpoint
/// attaches. A job that did not ask for diarization keeps the byte-identical
/// response shape it always had.
#[cfg(unix)]
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_diarization_unavailable_is_reported() {
    let (_model_guard, dir) = common::model_dir_without_speaker();
    let (port, shutdown) = common::start_server_with_jobs(&dir, 1).await;

    let asked = run_job_to_result(
        port,
        "?diarization=true",
        common::generate_wav(2, 16000),
        240,
    )
    .await;
    assert!(
        asked["text"].is_string(),
        "the transcript is still complete: {asked:?}"
    );
    assert_eq!(
        asked["diarization"]["status"], "unavailable",
        "a job that asked for diarization and got none must say so: {asked:?}"
    );
    assert_eq!(asked["diarization"]["reason"], "no_speaker_model");

    let plain = run_job_to_result(port, "", common::generate_wav(2, 16000), 240).await;
    assert!(
        plain.get("diarization").is_none(),
        "a job that never asked for diarization must keep the old response shape: {plain:?}"
    );

    let _ = shutdown.send(());
}
