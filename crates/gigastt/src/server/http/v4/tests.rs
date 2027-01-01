//! File-profile HTTP contracts with fake decoders and real listeners.
use super::*;
use crate::server::{
    RuntimeLimits, ServerConfig, config,
    http::state::JobServerState,
    jobs::{InMemoryJobStore, JobExecution, JobQueue, JobStore},
};
use axum::{body::Bytes, extract::State, http::StatusCode, response::IntoResponse};
use gigastt_core::{
    error::GigasttError,
    inference::{TranscribeResult, v4::LanguageHint},
    model::TranscriptStyle,
};
use serde_json::json;
use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{net::TcpListener, sync::Semaphore};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

mod capacity;
mod fixture;
mod metric_checks;
mod vad;

use capacity::BlockingDecoder;
use fixture::{TestServer, fake_runner, multilingual_state};

fn parse(query: &str) -> FileParams {
    FileParams::parse(&format!("/v1/transcribe?{query}").parse().unwrap()).unwrap()
}

#[test]
fn test_ctc_selectors_reject_rnnt_and_unsupported_decoding() {
    let profile = FileFamily::V4Ctc;
    let style = TranscriptStyle::E2e;
    assert_eq!(profile.model_id(style), "gigaam-v4-ctc-e2e-fp32");
    assert_eq!(profile.vocab_size(style), 146);
    assert!(
        validate_params(
            &parse("model_head=ctc&transcript_style=e2e&variant=gigaam-v4-ctc-e2e-fp32"),
            style,
            profile
        )
        .is_ok()
    );
    for q in [
        "model_head=rnnt",
        "variant=gigaam-v4-rnnt-e2e-fp32",
        "model_family=gigaam_multilingual_v2",
        "model_head=rnnt&variant=gigaam-v4-ctc-e2e-fp32",
        "model_precision=int8&format=bogus",
        "transcript_style=raw&hotwords=foo",
    ] {
        let status = validate_params(&parse(q), style, profile)
            .err()
            .map(|error| error.into_response().status());
        assert_eq!(status, Some(StatusCode::CONFLICT), "{q}");
    }
    for q in ["beam_size=8", "hotwords=foo", "language_hint=ru"] {
        assert!(validate_params(&parse(q), style, profile).is_err(), "{q}");
    }
}

#[test]
fn test_v4_query_profile_and_unsupported_options() {
    let p = parse(
        "model_family=gigaam_v4&model_head=rnnt&transcript_style=raw&model_precision=fp32&format=json&segments=true&punctuation=false",
    );
    assert!(validate_params(&p, TranscriptStyle::Raw, FileFamily::V4).is_ok());
    assert_eq!(p.export.segments, Some(true));
    assert_eq!(p.export.punctuation, Some(false));
    for query in [
        "language=ru",
        "hotwords=foo",
        "vad=true",
        "diarization=true",
        "itn=true",
        "channels=split",
        "codec=pcmu",
        "unknown_option=yes",
        "model_precision=int8",
        "transcript_style=e2e",
        "variant=rnnt",
    ] {
        assert!(
            validate_params(&parse(query), TranscriptStyle::Raw, FileFamily::V4).is_err(),
            "{query}"
        );
    }
}

#[test]
fn test_multilingual_query_hint_is_scoped_and_validated() {
    let default: LanguageHint = "ru".parse().unwrap();
    let family = FileFamily::MultilingualV2(default);
    assert_eq!(
        validate_params(&parse(""), TranscriptStyle::Raw, family).unwrap(),
        default
    );
    assert_eq!(
        validate_params(
            &parse("language_hint=kk-kz-en"),
            TranscriptStyle::Raw,
            family
        )
        .unwrap(),
        "kk-kz-en".parse().unwrap()
    );
    for query in [
        "language_hint=zz",
        "language=ru",
        "beam=4",
        "hotwords=test",
        "model_family=gigaam_v4",
    ] {
        assert!(
            validate_params(&parse(query), TranscriptStyle::Raw, family).is_err(),
            "{query}"
        );
    }
    assert!(
        validate_params(
            &parse("language_hint=en"),
            TranscriptStyle::Raw,
            FileFamily::V4
        )
        .is_err()
    );
}

#[test]
fn test_multilingual_openai_query_does_not_silently_drop_language() {
    for path in [
        "/v1/audio/transcriptions?language=ru",
        "/v1/audio/transcriptions?language_hint=kk",
    ] {
        assert!(validate_multilingual_openai_query(&path.parse().unwrap()).is_err());
    }
    assert!(
        validate_multilingual_openai_query(&"/v1/audio/transcriptions".parse().unwrap()).is_ok()
    );
}

#[tokio::test]
async fn test_multilingual_job_uses_submission_hint_not_server_default() {
    let store = Arc::new(InMemoryJobStore::new(RuntimeLimits::default()));
    let expected: LanguageHint = "kk".parse().unwrap();
    let state = multilingual_state(store.clone(), expected);
    let rejected = jobs::submit_job(
        State(state.clone()),
        "/v1/jobs?language_hint=zz".parse().unwrap(),
        Bytes::from_static(b"fixture"),
    )
    .await;
    assert!(rejected.is_err());
    assert!(store.next_queued().await.unwrap().is_none());
    let response = jobs::submit_job(
        State(state.clone()),
        "/v1/jobs?language_hint=kz".parse().unwrap(),
        Bytes::from_static(b"fixture"),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let id = store.next_queued().await.unwrap().unwrap();
    assert_eq!(store.language_hint(&id), Some(expected));
    assert_eq!(
        store
            .transition(&id, crate::server::jobs::JobTransition::Start)
            .await
            .unwrap(),
        crate::server::jobs::TransitionOutcome::Applied
    );
    let job = store.get(&id).await.unwrap().unwrap();
    let result = state
        .runner
        .execute(&id, store, job.body, job.params)
        .await
        .unwrap();
    assert_eq!(result.text, "test");
}

#[tokio::test]
async fn test_v4_metrics_are_opt_in_and_separate() {
    for (enabled, rate_limited) in [(false, false), (true, false), (true, true)] {
        metric_checks::check_listeners(enabled, rate_limited).await;
    }
}

#[tokio::test]
async fn test_v4_metrics_reject_nonloopback_and_bind_failure() {
    let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for (addr, expected) in [
        ("0.0.0.0:0".parse().unwrap(), "loopback"),
        (
            occupied.local_addr().unwrap(),
            "Failed to bind metrics listener",
        ),
    ] {
        let primary_probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let primary = primary_probe.local_addr().unwrap();
        drop(primary_probe);
        let mut config = ServerConfig::local(primary.port());
        config.metrics_enabled = true;
        config.metrics_listen = addr;
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            metric_checks::profile().serve(config, None, None),
        )
        .await
        .expect("invalid configuration must fail before serving")
        .unwrap_err();
        assert!(format!("{error:#}").contains(expected), "{error:#}");
        // A failed metrics bind cannot retain the already-bound API socket.
        TcpListener::bind(primary).await.unwrap();
    }
}

#[tokio::test]
async fn test_v4_metrics_listener_released_when_server_aborted() {
    let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let mut config = ServerConfig::local(0);
    config.metrics_enabled = true;
    config.metrics_listen = address;
    let server = tokio::spawn(metric_checks::profile().serve(config, None, None));
    metric_checks::wait_until_scrapable(&server, address).await;
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if TcpListener::bind(address).await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn test_v4_file_vad_uses_one_file_runner_for_all_consumers() {
    let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);
    let mut config = ServerConfig::local(addr.port());
    config.limits.max_audio_secs = 75;
    config.limits.jobs_enabled = true;
    let calls = Arc::new(AtomicUsize::new(0));
    let decode = vad::decoder(calls.clone());
    let server = TestServer::start(config, FileFamily::V4Vad, decode, 5);
    server.wait_until_ready().await;
    vad::check_metadata(&server).await;
    vad::reject_overrides(&server).await;
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    vad::check_transcription(&server).await;
    vad::check_stream(&server).await;
    vad::check_openai(&server).await;
    vad::check_job(&server).await;
    assert_eq!(calls.load(Ordering::Relaxed), 5);
    server.stop().await;
}

#[tokio::test]
async fn test_v4_pool_checkout_timeout_upload_retry_hint() {
    // Saturate the real file-profile upload route without loading a model.
    // The fake decoder holds the input permit until explicitly released.
    for (configured, expected) in [(30, 30), (7, 7), (0, 1)] {
        let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let mut config = ServerConfig::local(addr.port());
        config.limits.pool_checkout_timeout_secs = configured;
        let blocking = BlockingDecoder::new();
        let server = TestServer::start(config, FileFamily::V4, blocking.decoder(None), 5);
        let (retry_after, payload) = capacity::saturate(&server, &blocking).await;
        server.stop().await;
        assert_eq!(blocking.calls.load(Ordering::Relaxed), 1);
        assert_eq!(payload["code"], "upload_busy");
        assert_eq!(retry_after, expected.to_string(), "configured={configured}");
        assert_eq!(payload["retry_after_ms"], expected * 1000);
    }
}

#[tokio::test(start_paused = true)]
async fn test_v4_pool_checkout_timeout_semaphore_waits() {
    // Exercise the real FileRunner and the native WS checkout timeout
    // expression against the same normalized limits and occupied slot.
    for configured in [0_u64, 7, 30] {
        let mut runner = fake_runner(Arc::new(|_, _, _, _| panic!("unexpected decode")));
        let mut limits = RuntimeLimits {
            pool_checkout_timeout_secs: configured,
            ..Default::default()
        };
        limits.normalize_pool_checkout_timeout();
        runner.limits = Arc::new(limits);
        let held = runner.slot.clone().acquire_owned().await.unwrap();
        let start = tokio::time::Instant::now();
        let (file, native) = tokio::join!(
            capacity::file_wait(&runner, start),
            capacity::native_wait(&runner, start),
        );
        let expected = configured.max(1);
        assert_eq!(file, Duration::from_secs(expected));
        assert_eq!(native, Duration::from_secs(expected));
        capacity::check_timeout_response(&runner, expected).await;
        assert_eq!(runner.slot.available_permits(), 0);
        drop(held);
        assert_eq!(runner.slot.available_permits(), 1);
    }
}

#[test]
fn test_v4_timeout_marker_matches_job_error_contract() {
    assert_eq!(RunError::Timeout.to_string(), "inference_timeout");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_v4_cancel_running_keeps_permit_until_native_completion() {
    let blocking = BlockingDecoder::new();
    let runner = fake_runner(blocking.decoder(None));
    let abort = Arc::new(AtomicBool::new(false));
    let task = capacity::start_run(runner.clone(), abort.clone());
    blocking.wait_until_entered().await;
    abort.store(true, Ordering::Relaxed);
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap(),
        Err(RunError::Core(GigasttError::Cancelled))
    ));
    blocking.check_native_completion(&runner).await;
}

#[tokio::test]
async fn test_v4_cancelled_waiter_never_decodes() {
    let calls = Arc::new(AtomicUsize::new(0));
    let runner = fake_runner(Arc::new({
        let calls = calls.clone();
        move |_, _, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Err(GigasttError::Cancelled)
        }
    }));
    let _occupied = runner.slot.clone().acquire_owned().await.unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    assert!(matches!(
        runner
            .run(
                Bytes::from_static(b"fixture"),
                LanguageHint::default(),
                flag
            )
            .await,
        Err(RunError::Core(GigasttError::Cancelled))
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_v4_timeout_and_disconnect_abort_without_releasing_native_slot() {
    for disconnect in [false, true] {
        let blocking = BlockingDecoder::new();
        let mut runner = fake_runner(blocking.decoder(Some(3.0)));
        let limits = RuntimeLimits {
            max_audio_secs: 3,
            inference_timeout_secs: 1,
            ..Default::default()
        };
        runner.limits = Arc::new(limits);
        let task = capacity::start_run(runner.clone(), Arc::new(AtomicBool::new(false)));
        blocking.wait_until_entered().await;
        if disconnect {
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
        } else {
            assert!(matches!(
                tokio::time::timeout(Duration::from_secs(3), task)
                    .await
                    .unwrap()
                    .unwrap(),
                Err(RunError::Timeout)
            ));
        }
        blocking.check_native_completion(&runner).await;
    }
}
