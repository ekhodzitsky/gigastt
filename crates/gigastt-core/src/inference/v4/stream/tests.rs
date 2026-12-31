//! Keep the test entry points stable for exact filters and archived runs.
use super::*;
use crate::runtime::RuntimeError;

mod ctc;
mod mock;
mod multilingual;
mod session;
mod timing;
use mock::*;

// Reconstructing an archived finished state must not load a real model. The
// test-delegating counters in the oracle will catch any accidental call.
pub(super) fn finished_replay_engine() -> V4StreamingEngine {
    let mut engine = Arc::try_unwrap(mock_engine(Arc::new(Faults::default())))
        .unwrap_or_else(|_| panic!("mock owner should be unique"));
    engine.profile = StreamProfile::Multilingual;
    engine
}

#[test]
fn test_v4_streaming_pcm_mel_partition_carry_and_short_final() {
    session::pcm_mel_partition_carry_and_short_final();
}

#[test]
fn test_v4_streaming_publication_and_independent_context_reset() {
    session::publication_and_independent_context_reset();
}

#[test]
fn test_v4_streaming_preflight_rejections_leave_state_and_release_slot() {
    session::preflight_rejections_leave_state_and_release_slot();
}

#[test]
fn test_v4_streaming_runtime_errors_and_post_native_cancellation_require_reset() {
    for mode in [0, 1] {
        for stage in 1..=4 {
            session::fault_requires_reset(stage, mode);
        }
    }
}

#[test]
fn test_v4_streaming_malformed_cache_and_position_outputs_fail_closed() {
    session::malformed_cache_and_position_outputs_fail_closed();
}

#[test]
fn test_v4_streaming_error_after_prior_delta_preserves_only_returned_output() {
    session::error_after_prior_delta_preserves_only_returned_output();
}

#[test]
fn test_v4_streaming_wait_cancel_leaves_session_untouched_and_other_owner_runs() {
    session::wait_cancel_leaves_session_untouched_and_other_owner_runs();
}

#[test]
fn test_v4_ctc_collapse_across_packets_and_blank() {
    ctc::collapse_across_packets_and_blank();
}

#[test]
fn test_v4_ctc_streaming_state_reset_and_independent_heads() {
    ctc::streaming_state_reset_and_independent_heads();
}

#[test]
fn test_multilingual_conditioning_reset_and_exact_cache_blank_geometry() {
    multilingual::conditioning_reset_and_exact_cache_blank_geometry();
}

#[test]
fn test_multilingual_real_state_path_keeps_two_hints_and_resets_after_eof_and_fault() {
    multilingual::independent_hints_and_reset();
}

#[test]
fn test_multilingual_raw_native_corrects_wire_onset_and_preserves_confidence() {
    timing::test_multilingual_raw_native_corrects_wire_onset_and_preserves_confidence();
}

#[test]
fn test_multilingual_raw_native_preserves_nonshared_and_genuine_lexical_starts() {
    timing::test_multilingual_raw_native_preserves_nonshared_and_genuine_lexical_starts();
}

#[test]
fn test_multilingual_public_native_timing_publishes_once_with_context_and_reset() {
    timing::test_multilingual_public_native_timing_publishes_once_with_context_and_reset();
}

#[test]
fn test_multilingual_raw_native_keeps_original_when_eof_precedes_lexical_onset() {
    timing::test_multilingual_raw_native_keeps_original_when_eof_precedes_lexical_onset();
}
