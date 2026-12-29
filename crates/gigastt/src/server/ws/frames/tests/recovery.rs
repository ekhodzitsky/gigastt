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
