use super::*;
use gigastt_core::inference::EndpointMode;
use gigastt_core::test_support::{
    FailingStreamFactory, load_rnnt_engine_with_factory, write_rnnt_layout,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

#[tokio::test]
async fn test_catch_unwind_preserves_ownership_across_panic() {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let factory = FailingStreamFactory::new(false, true);
    let engine = load_rnnt_engine_with_factory(dir.path(), 1, Box::new(factory.clone())).unwrap();
    let mut slot = engine.pool.checkout().await.unwrap().into_owned();
    let mut state = engine.create_state(false);
    state.endpoint_mode = EndpointMode::Manual;
    state.endpoint_silence = EndpointSilence::new(1500).unwrap();
    state.commit_policy = CommitPolicy::OnFinalize;
    factory.arm(1);
    let samples = vec![0.0; 16_000];
    let result = catch_unwind(AssertUnwindSafe(|| {
        engine.process_chunk(&samples, &mut state, &mut slot)
    }));
    assert!(result.is_err());
    let mut fresh = engine.create_state(false);
    transfer_session_settings(&mut state, &mut fresh);
    assert_eq!(fresh.endpoint_mode, EndpointMode::Manual);
    assert_eq!(fresh.endpoint_silence.milliseconds(), 1500);
    assert_eq!(fresh.commit_policy, CommitPolicy::OnFinalize);
    assert!(fresh.audio_buffer.is_empty());
    factory.arm(usize::MAX);
    engine
        .process_chunk(&samples, &mut fresh, &mut slot)
        .unwrap();
    drop(slot);
    assert_eq!(engine.pool.available(), 1);
}

#[cfg(feature = "diarization")]
#[test]
fn test_configured_vad_survives_reconfiguration_but_not_decoder_recovery() {
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let engine = gigastt_core::test_support::load_rnnt_engine(dir.path(), 1).unwrap();
    let mut first = engine.create_state(false);
    let mut cfg = *engine.vad_config();
    cfg.min_silence_ms = 1800;
    first.vad_endpointer = Some(gigastt_core::vad::VadEndpointer::new(&cfg));
    let mut next = engine.create_state(false);
    reconfigure_before_audio(&mut first, &mut next);
    assert!(next.vad_endpointer.is_some());
    let mut recovered = engine.create_state(false);
    transfer_session_settings(&mut next, &mut recovered);
    assert!(recovered.vad_endpointer.is_none());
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

#[tokio::test]
async fn test_mixed_configure_errors_keep_wire_order_and_allow_replacement() {
    use crate::server::{ServerConfig, run_with_config_listener};
    use futures_util::StreamExt;
    use tokio_tungstenite::tungstenite::Message;
    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let engine = gigastt_core::test_support::load_rnnt_engine(dir.path(), 1).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let serve = run_with_config_listener(engine, ServerConfig::local(port), Some(rx), listener);
    let server = tokio::spawn(serve);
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
            let message = ws.next().await.unwrap().unwrap();
            let value: serde_json::Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
            assert_eq!(value.get("code").unwrap_or(&value["type"]), expected);
        }
        tx.send(()).unwrap();
        server.await.unwrap().unwrap();
    }).await.unwrap();
}

#[cfg(feature = "diarization")]
#[tokio::test]
async fn test_configure_initialization_keeps_reactor_responsive() {
    let control = StreamControl {
        abort: &Arc::new(AtomicBool::new(false)),
        partial: &Default::default(),
        shutdown: &CancellationToken::new(),
        disconnected: &CancellationToken::new(),
        timeout_secs: 0,
        deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(10),
    };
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
