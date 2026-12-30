use super::*;
use gigastt_core::inference::{CommitPolicy, EndpointMode, EndpointSilence};
use gigastt_core::test_support::{
    FailingStreamFactory, load_rnnt_engine_with_factory, write_rnnt_layout,
};
use std::time::Duration;

#[tokio::test]
async fn test_catch_unwind_preserves_ownership_across_panic() {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let factory = FailingStreamFactory::new(false, true);
    let engine =
        Arc::new(load_rnnt_engine_with_factory(dir.path(), 1, Box::new(factory.clone())).unwrap());
    let slot = engine.pool.checkout().await.unwrap().into_owned();
    let mut state = engine.create_state(false);
    let abort = Arc::new(AtomicBool::new(false));
    state.abort = Some(abort.clone());
    state.endpoint_mode = EndpointMode::Manual;
    state.endpoint_silence = EndpointSilence::new(1500).unwrap();
    state.commit_policy = CommitPolicy::OnFinalize;
    factory.arm(1);
    let worker = engine.clone();
    let (mut decoder, result) = Decoder { state, slot }
        .spawn(move |mut decoder| {
            let result = decoder
                .catch(|d| worker.process_chunk(&vec![0.0; 16_000], &mut d.state, &mut d.slot));
            (decoder, result)
        })
        .await
        .unwrap();
    assert!(result.is_err());
    assert_eq!(engine.pool.available(), 0);
    decoder.reset(&engine);
    let fresh = &mut decoder.state;
    assert!(Arc::ptr_eq(fresh.abort.as_ref().unwrap(), &abort));
    assert_eq!(fresh.endpoint_mode, EndpointMode::Manual);
    assert_eq!(fresh.endpoint_silence.milliseconds(), 1500);
    assert_eq!(fresh.commit_policy, CommitPolicy::OnFinalize);
    assert!(fresh.audio_buffer.is_empty());
    factory.arm(usize::MAX);
    engine
        .process_chunk(&vec![0.0; 16_000], fresh, &mut decoder.slot)
        .unwrap();
    drop(decoder);
    assert_eq!(engine.pool.available(), 1);
}

#[tokio::test(start_paused = true)]
async fn test_cancelled_decode_retains_slot_until_worker_exits() {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let engine = gigastt_core::test_support::load_rnnt_engine(dir.path(), 1).unwrap();
    for disconnect in [false, true] {
        check_blocked_decode(&engine, disconnect).await;
    }
}

async fn check_blocked_decode(engine: &Engine, disconnect: bool) {
    let state = engine.create_state(false);
    let slot = engine.pool.checkout().await.unwrap().into_owned();
    let (release, gate) = std::sync::mpsc::channel();
    let (start, ready) = tokio::sync::oneshot::channel();
    let handle = Decoder { state, slot }.spawn(move |decoder| {
        start.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(decoder);
    });
    ready.await.unwrap();
    let signals = Signals::default();
    let control = signals.control(1, 10);
    let pending = await_decode(handle, &control);
    tokio::pin!(pending);
    assert!(futures_util::poll!(&mut pending).is_pending());
    let expected = if disconnect {
        control.disconnected.cancel();
        StreamAbort::Cancelled
    } else {
        tokio::time::advance(Duration::from_secs(1)).await;
        StreamAbort::Timeout
    };
    assert_eq!(pending.await.err(), Some(expected));
    assert!(control.abort.load(Ordering::Relaxed));
    assert_eq!(engine.pool.available(), 0);
    tokio::time::resume();
    release.send(()).unwrap();
    let checkout = tokio::time::timeout(Duration::from_secs(2), engine.pool.checkout());
    drop(checkout.await.unwrap().unwrap());
    tokio::time::pause();
    assert_eq!(engine.pool.available(), 1);
}

#[cfg(feature = "diarization")]
#[test]
fn test_configured_vad_survives_reconfiguration_but_not_decoder_recovery() {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let engine = gigastt_core::test_support::load_rnnt_engine(dir.path(), 1).unwrap();
    let mut first = engine.create_state(false);
    let abort = Arc::new(AtomicBool::new(false));
    first.abort = Some(abort.clone());
    let mut cfg = *engine.vad_config();
    cfg.min_silence_ms = 1800;
    first.vad_endpointer = Some(gigastt_core::vad::VadEndpointer::new(&cfg));
    let mut next = engine.create_state(false);
    reconfigure_before_audio(&mut first, &mut next);
    assert!(next.vad_endpointer.is_some());
    assert!(Arc::ptr_eq(next.abort.as_ref().unwrap(), &abort));
    let mut recovered = engine.create_state(false);
    transfer_session_settings(&mut next, &mut recovered);
    assert!(recovered.vad_endpointer.is_none());
}

#[test]
fn test_malformed_configure_reports_only_the_invalid_field() {
    for (field, value, expected) in [
        ("endpoint_silence_ms", "-1", "invalid_endpoint_silence_ms"),
        ("sample_rate", "4294967296", "invalid_sample_rate"),
        ("sample_rate", r#""16000""#, "invalid_sample_rate"),
        ("punctuation", r#""secret""#, "invalid_configure"),
    ] {
        let text = format!(r#"{{"type":"configure","{field}":{value}}}"#);
        assert!(serde_json::from_str::<crate::server::ws::ClientMessage>(&text).is_err());
        let Some(ServerMessage::Error { code, message, .. }) = malformed_configure(&text) else {
            panic!("Expected error for {field}");
        };
        assert_eq!(code, expected);
        assert_eq!(message, format!("Invalid value for {field}"));
    }
    assert!(malformed_configure(r#"{"type":"other","sample_rate":-1}"#).is_none());
    assert!(malformed_configure("not JSON").is_none());
}

#[test]
fn test_configure_rejects_whole_message_in_protocol_order() {
    let check = |started, version: &str, silence| {
        validate_configure(
            started,
            Some(version.into()),
            Some(silence),
            Some("invalid"),
        )
    };
    assert!(matches!(check(true, "9", 0), Err(ConfigureError::TooLate)));
    assert!(matches!(
        check(false, "9", 0),
        Err(ConfigureError::Protocol(_))
    ));
    assert!(matches!(
        check(false, "1.1", 0),
        Err(ConfigureError::Silence(_))
    ));
    assert!(matches!(
        check(false, "1.2", 1500),
        Err(ConfigureError::Commit)
    ));
}

#[test]
fn test_configure_absence_and_explicit_replacement_are_distinct() {
    let (silence, policy) = validate_configure(false, None, None, None).unwrap();
    assert!(silence.is_none() && policy.is_none());
    let (silence, policy) =
        validate_configure(false, None, Some(1500), Some("ON_FINALIZE")).unwrap();
    assert_eq!(silence.unwrap().milliseconds(), 1500);
    assert_eq!(policy, Some(CommitPolicy::OnFinalize));
}

#[cfg(feature = "diarization")]
#[tokio::test]
async fn test_configure_initialization_keeps_reactor_responsive() {
    let signals = Signals::default();
    let control = signals.control(0, 10);
    let (release, gate) = std::sync::mpsc::channel();
    let gate = Arc::new(std::sync::Mutex::new(gate));
    let loaded = Arc::new(std::sync::OnceLock::new());
    let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let create = || {
        let gate = Arc::clone(&gate);
        let loaded = Arc::clone(&loaded);
        let attempts = Arc::clone(&attempts);
        move || {
            *loaded.get_or_init(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                gate.lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .is_ok()
            })
        }
    };
    let timer = async {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let _ = release.send(());
    };
    let (first, second, ()) = tokio::join!(
        initialize_stream_state(create(), &control),
        initialize_stream_state(create(), &control),
        timer,
    );
    assert!(first.unwrap().unwrap(), "loader blocked the reactor timer");
    assert!(second.unwrap().unwrap());
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

enum TailCase {
    Empty,
    Audio,
    Error,
    Panic,
    Cancelled,
}

async fn finish_without_socket(case: TailCase) -> StopResult {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let factory = FailingStreamFactory::new(false, matches!(case, TailCase::Panic));
    let engine =
        Arc::new(load_rnnt_engine_with_factory(dir.path(), 1, Box::new(factory.clone())).unwrap());
    let mut slot = engine.pool.checkout().await.unwrap().into_owned();
    let mut state = engine.create_state(false);
    if !matches!(case, TailCase::Empty | TailCase::Cancelled) {
        engine
            .process_chunk(&[0.0; 1600], &mut state, &mut slot)
            .unwrap();
        if matches!(case, TailCase::Error | TailCase::Panic) {
            factory.arm(1);
        }
    }
    let control = StreamControl {
        abort: &Arc::new(AtomicBool::new(matches!(case, TailCase::Cancelled))),
        partial: &Default::default(),
        shutdown: &CancellationToken::new(),
        disconnected: &CancellationToken::new(),
        timeout_secs: 0,
        deadline: tokio::time::Instant::now() + Duration::from_secs(5),
    };
    let outcome = Decoder { state, slot }
        .finish(engine.clone(), &control)
        .await;
    assert_eq!(engine.pool.available(), 1);
    outcome
}

#[tokio::test]
async fn test_stop_distinguishes_empty_audio_and_failed_tail_without_socket() {
    let empty = finish_without_socket(TailCase::Empty).await;
    assert!(matches!(empty, Ok(seg) if seg.is_final && seg.text.is_empty()));
    let audio = finish_without_socket(TailCase::Audio).await;
    assert!(matches!(audio, Ok(seg) if seg.is_final && seg.text.contains("hi")));
    let failed = finish_without_socket(TailCase::Error).await;
    assert!(matches!(failed, Err(StopFailure::Decode(_))));
    let panicked = finish_without_socket(TailCase::Panic).await;
    assert!(matches!(panicked, Err(StopFailure::Panic)));
    let cancelled = finish_without_socket(TailCase::Cancelled).await;
    assert!(matches!(
        cancelled,
        Err(StopFailure::Abort(StreamAbort::Cancelled))
    ));
}
