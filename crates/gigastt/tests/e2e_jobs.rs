//! End-to-end tests for the asynchronous `/v1/jobs` API.
//!
//! All tests require the GigaAM model to be downloaded (~225 MB INT8).
//! Run with: `cargo test --test e2e_jobs -- --ignored --test-threads=1`

mod common;

use reqwest::Client;
use serde_json::Value;
use std::time::Duration;
use tokio::time::{sleep, timeout};

fn client(seconds: u64) -> Client {
    Client::builder()
        .timeout(Duration::from_secs(seconds))
        .build()
        .unwrap()
}

fn endpoint(port: u16, route: &str) -> String {
    format!("http://127.0.0.1:{port}/v1/{route}")
}

async fn get_json(client: &Client, url: &str) -> Value {
    let r = client.get(url).send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.json().await.unwrap()
}

async fn check_slot(client: &Client, port: u16) {
    let wav = common::generate_wav(1, 16000);
    let request = client.post(endpoint(port, "transcribe")).body(wav);
    assert_eq!(request.send().await.unwrap().status(), 200);
}

async fn submit_job(client: &Client, url: &str, body: Vec<u8>) -> String {
    let response = client.post(url).body(body).send().await.expect("POST job");
    assert_eq!(response.status(), 202);
    let submission: Value = response.json().await.unwrap();
    assert_eq!(submission["status"], "queued");
    submission["job_id"].as_str().unwrap().to_owned()
}

async fn first_partial(client: &Client, url: &str) -> String {
    loop {
        let status = get_json(client, url).await;
        assert!(
            matches!(status["status"].as_str(), Some("queued" | "processing")),
            "{status}"
        );
        if let Some(text) = status["partial"]["text"].as_str()
            && let Some(word) = text.split_whitespace().next()
        {
            return word.to_owned();
        }
        sleep(Duration::from_millis(20)).await;
    }
}

#[ignore = "requires model"]
#[tokio::test]
async fn test_job_cancel_processing_keeps_readable_partial() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = client(30);
    let clip = gigastt::inference::audio::decode_audio_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/golos_00.wav"
    ))
    .unwrap();
    let audio = clip.repeat(50);
    let body = gigastt::inference::audio::encode_wav_pcm16(&audio, 16000);
    let jobs = endpoint(port, "jobs");
    let id = submit_job(&client, &jobs, body).await;
    let url = format!("{jobs}/{id}");
    let first_word = timeout(Duration::from_secs(60), first_partial(&client, &url))
        .await
        .unwrap();
    assert_eq!(client.delete(&url).send().await.unwrap().status(), 204);
    // A subsequent transcription shares the only triplet: success verifies
    // that the cancelled decode relinquished it without finishing the file.
    check_slot(&client, port).await;
    let status = get_json(&client, &url).await;
    assert_eq!(status["status"], "cancelled");
    assert!(
        status["partial"]["text"]
            .as_str()
            .unwrap()
            .starts_with(&first_word)
    );
    assert_eq!(status["partial"]["is_final"], false);
    let result = client.get(format!("{url}/result")).send().await.unwrap();
    assert_eq!(result.status(), 409);
    let _ = shutdown.send(());
}

/// POST /v1/jobs returns 404 when the feature is not enabled.
#[ignore = "requires model"]
#[tokio::test]
async fn test_jobs_disabled_returns_404() {
    let (port, shutdown) = common::start_server(&common::model_dir()).await;

    let post = client(10)
        .post(endpoint(port, "jobs"))
        .body(common::generate_wav(1, 16000));
    assert_eq!(post.send().await.unwrap().status(), 404);
    let _ = shutdown.send(());
}

async fn wait_for_job(client: &Client, url: &str, polls: usize) -> Value {
    for _ in 0..polls {
        let status = get_json(client, url).await;
        if matches!(
            status["status"].as_str(),
            Some("done" | "failed" | "cancelled")
        ) {
            return status;
        }
        sleep(Duration::from_millis(250)).await;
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
    let client = Client::new();

    // Submit a long WAV so the job stays queued for a moment.
    let jobs = endpoint(port, "jobs");
    let job_id = submit_job(&client, &jobs, common::generate_wav(30, 16000)).await;

    // Cancel immediately while still queued.
    let cancel = client.delete(format!("{jobs}/{job_id}"));
    assert_eq!(cancel.send().await.unwrap().status(), 204);

    // Synchronous transcription should succeed without waiting for the cancelled job.
    timeout(Duration::from_secs(30), check_slot(&client, port))
        .await
        .unwrap();

    let _ = shutdown.send(());
}

#[ignore = "requires model"]
#[tokio::test]
async fn test_cancel_waiting_job_frees_worker_while_pool_stays_busy() {
    let limits = gigastt::server::RuntimeLimits {
        jobs_enabled: true,
        pool_checkout_timeout_secs: 30,
        ..Default::default()
    };
    let (port, stop) =
        common::start_server_with_pool_and_limits(&common::model_dir(), 1, limits).await;
    let held = common::ws_connect(port).await;
    let client = Client::new();
    let jobs = endpoint(port, "jobs");
    let wait_for_worker = || async {
        let audio = common::generate_wav(1, 16000);
        let id = submit_job(&client, &jobs, audio).await;
        let url = format!("{jobs}/{id}");
        loop {
            let status = get_json(&client, &url).await;
            if status["status"] == "processing" {
                return url;
            }
            assert_eq!(status["status"], "queued", "{status}");
            sleep(Duration::from_millis(20)).await;
        }
    };
    let limit = Duration::from_secs(5);
    let first = timeout(limit, wait_for_worker()).await.unwrap();
    assert_eq!(client.delete(&first).send().await.unwrap().status(), 204);
    let next = timeout(limit, wait_for_worker()).await.unwrap();
    drop(held);
    assert_eq!(wait_for_job(&client, &next, 40).await["status"], "done");
    assert_eq!(
        wait_for_job(&client, &first, 1).await["status"],
        "cancelled"
    );
    let _ = stop.send(());
}

/// SSE event stream emits progress and a terminal done event.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_sse_events() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = Client::new();

    let jobs = endpoint(port, "jobs");
    let job_id = submit_job(&client, &jobs, common::generate_wav(10, 16000)).await;

    // Connect to the SSE stream before the job finishes.
    let events = client.get(format!("{jobs}/{job_id}/events"));
    let resp = events.send().await.unwrap();
    assert_eq!(resp.status(), 200);

    // SSE lines may cross transport chunks. Require a single terminal event and EOF.
    let body = timeout(Duration::from_secs(30), resp.text())
        .await
        .expect("job event stream did not close")
        .unwrap();
    let events: Vec<Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| serde_json::from_str(data).expect("SSE event JSON"))
        .collect();
    let (last, updates) = events.split_last().expect("no job events");
    assert_eq!(last["type"], "done");
    assert!(!updates.is_empty());
    assert!(updates.iter().all(|event| event["type"] == "progress"));

    let _ = shutdown.send(());
}

/// A job with invalid audio eventually fails with a sanitized, client-safe error.
#[ignore = "requires model"]
#[tokio::test]
async fn test_job_invalid_audio_fails_with_sanitized_error() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = Client::new();

    let jobs = endpoint(port, "jobs");
    let job_id = submit_job(&client, &jobs, b"not-a-wav-file".to_vec()).await;

    let url = format!("{jobs}/{job_id}");
    let final_status = wait_for_job(&client, &url, 60).await;

    assert_eq!(final_status["status"], "failed");
    assert!(
        final_status["error"].as_str().unwrap().contains("decode"),
        "error should be sanitized for clients: {final_status:?}"
    );

    let _ = shutdown.send(());
}

/// Submit → poll → fetch the result, returning the parsed result body.
async fn run_job_to_result(port: u16, query: &str, audio: Vec<u8>, polls: usize) -> Value {
    let client = client(10);
    let jobs = format!("http://127.0.0.1:{port}/v1/jobs{query}");
    let job_id = submit_job(&client, &jobs, audio).await;

    let url = format!("{}/{job_id}", endpoint(port, "jobs"));
    let status = wait_for_job(&client, &url, polls).await;
    assert_eq!(status["status"], "done", "{status}");
    assert_eq!(status["percent"], 100, "{status}");

    get_json(&client, &format!("{url}/result")).await
}

#[ignore = "requires model"]
#[tokio::test]
async fn test_job_raw_telephony_matches_rest() {
    let (port, shutdown) = common::start_server_with_jobs(&common::model_dir(), 1).await;
    let client = client(30);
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
        let expected: Value = rest.json().await.unwrap();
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

    let transcribe = |query| run_job_to_result(port, query, common::generate_wav(2, 16000), 240);
    let asked = transcribe("?diarization=true").await;
    assert!(asked["text"].is_string(), "{asked:?}");
    assert_eq!(asked["diarization"]["status"], "unavailable");
    assert_eq!(asked["diarization"]["reason"], "no_speaker_model");
    let plain = transcribe("").await;
    assert!(plain.get("diarization").is_none(), "{plain:?}");

    let _ = shutdown.send(());
}
