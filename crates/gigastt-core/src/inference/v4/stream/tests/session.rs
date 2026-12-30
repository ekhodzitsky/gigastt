use super::*;
use V4StreamContext::{Ms160, Ms320, Ms640};
use V4StreamingStyles::{Both, E2e, Raw};

pub(super) fn pcm_mel_partition_carry_and_short_final() {
    // Exact expected windows are independent of how the caller splits input.
    let source = (0..16037).map(|i| i as f32).collect::<Vec<_>>();
    for parts in [vec![319, 1, 160, 481, 2048, 13028], vec![8000, 8037]] {
        let mut wave = Vec::new();
        let mut pending = Vec::new();
        let mut seen = Vec::new();
        let mut start = 0;
        for n in parts {
            wave.extend_from_slice(&source[start..start + n]);
            start += n;
            let count = complete_mel_frames(wave.len());
            let values = mock_mel(&wave);
            wave.drain(..count * HOP);
            let ready = take_mel(&mut pending, values, 32, false);
            if ready.valid > 0 {
                seen.extend_from_slice(&ready.values[..ready.valid]);
            }
            assert!(wave.len() < 320);
            assert!(pending.len() / MELS < 32);
        }
        let ready = take_mel(&mut pending, vec![], 32, true);
        seen.extend_from_slice(&ready.values[..ready.valid]);
        assert_eq!(ready.valid, 3);
        assert_eq!(ready.physical, 32);
        assert!(ready.values[3..32].iter().all(|x| *x == 0.0));
        assert_eq!(seen, (0..99).map(|f| (f * HOP) as f32).collect::<Vec<_>>());
        assert_eq!(wave, source[99 * HOP..]);
        assert!(pending.is_empty());
    }
    assert_eq!(complete_mel_frames(319), 0);
}
pub(super) fn publication_and_independent_context_reset() {
    let engine = mock_engine(Arc::default());
    let mut a = engine.start_session(Ms160, Raw).unwrap();
    let mut b = engine.start_session(Ms640, E2e).unwrap();
    assert!(engine.start_session(Ms320, Both).is_err());
    let first = a.push_pcm(&[0.; 319], false, None).unwrap();
    assert_eq!(first.encoded_frames, 0);
    let out = a.push_pcm(&[0.; 2561], false, None).unwrap();
    assert_eq!(out.encoded_frames, 4);
    assert!(out.e2e.is_none());
    let delta = out.raw.unwrap();
    assert_eq!(delta.text, "alpha");
    assert_eq!(delta.tokens.len(), 2);
    assert_eq!(delta.tokens[0].frame, 0);
    assert_eq!(delta.words[0].word, "alpha");
    assert_eq!(delta.words[0].end, 0.04);
    assert_eq!(b.state.as_ref().unwrap().acoustic.position, 0);
    assert_eq!(floats(&a.state.as_ref().unwrap().acoustic.layers[0])[0], 1.);
    assert_eq!(floats(&b.state.as_ref().unwrap().acoustic.layers[0])[0], 0.);
    check_e2e(&mut b);
    let out = a.flush(None).unwrap();
    assert_eq!(out.raw.unwrap().text, " beta");
    assert!(out.finished);
    let out = a.push_pcm(&[f32::NAN], false, None).unwrap();
    assert_eq!(out.samples, 2880);
    assert!(out.raw.unwrap().tokens.is_empty());
    a.reset(Ms320).unwrap();
    assert_eq!(a.state.as_ref().unwrap().samples, 0);
    assert_eq!(floats(&a.state.as_ref().unwrap().acoustic.layers[0])[0], 0.);
    drop(b);
    assert_eq!(engine.active.load(Ordering::Acquire), 1);
    assert!(engine.start_session(Ms160, Both).is_ok());
}

fn check_e2e(b: &mut V4StreamingSession) {
    let out = b.push_pcm(&[0.; 320], true, None).unwrap();
    assert!(out.raw.is_none());
    assert_eq!(out.encoded_frames, 1);
    let delta = out.e2e.unwrap();
    assert_eq!(delta.text, "alpha beta");
    assert_eq!(delta.words[1].end, 0.02);
}
pub(super) fn preflight_rejections_leave_state_and_release_slot() {
    let faults = Arc::new(Faults::default());
    let engine = mock_engine(faults.clone());
    let mut s = engine.start_session(Ms160, Both).unwrap();
    let cancel = AtomicBool::new(true);
    assert!(matches!(
        s.push_pcm(&[0.; 320], true, Some(&cancel)),
        Err(GigasttError::Cancelled)
    ));
    assert!(s.push_pcm(&[f32::NAN], false, None).is_err());
    assert!(s.push_pcm(&[0.; 16001], false, None).is_err());
    assert_eq!(s.state.as_ref().unwrap().samples, 0);
    s.state.as_mut().unwrap().samples = V4_STREAM_MAX_SESSION_SAMPLES;
    assert!(matches!(
        s.push_pcm(&[0.], false, None),
        Err(GigasttError::AudioTooLong { .. })
    ));
    assert_eq!(
        s.state.as_ref().unwrap().samples,
        V4_STREAM_MAX_SESSION_SAMPLES
    );
    assert!(faults.untouched_after(0));
    assert!(engine.request.try_lock().is_some());
}
pub(super) fn fault_requires_reset(stage: usize, mode: usize) {
    let faults = Arc::new(Faults::default());
    let engine = mock_engine(faults.clone());
    let mut s = engine.start_session(Ms160, Both).unwrap();
    let mut other = engine.start_session(Ms320, Raw).unwrap();
    // On this preflight packet we have retained audio but no native call.
    s.push_pcm(&[0.; 319], false, None).unwrap();
    faults.set(stage, mode);
    let err = s
        .push_pcm(&[0.; 1], true, Some(&faults.cancel))
        .unwrap_err();
    if mode == 1 {
        assert!(matches!(err, GigasttError::Cancelled));
    } else {
        assert!(matches!(err, GigasttError::Inference { .. }));
    }
    assert!(s.state.is_none());
    assert!(s.flush(None).is_err());
    assert!(faults.untouched_after(stage));
    assert!(engine.request.try_lock().is_some());
    faults.set(0, 0);
    assert!(other.push_pcm(&[0.; 320], true, None).is_ok());
    s.reset(Ms160).unwrap();
    assert_eq!(s.state.as_ref().unwrap().samples, 0);
    assert!(s.push_pcm(&[0.; 320], true, None).is_ok());
    drop(s);
    drop(other);
    assert_eq!(engine.active.load(Ordering::Acquire), 0);
}
pub(super) fn malformed_cache_and_position_outputs_fail_closed() {
    let shapes: &[&[usize]] = &[&[1, 2]];
    let data = || f32_tensor(&[1, 1, 1], vec![0.]).unwrap();
    let check_step = |length, position, cache_valid| {
        let cache = f32_tensor(&[1, 2], vec![0.; 2]).unwrap();
        let outputs = vec![
            data(),
            scalar(length).unwrap(),
            scalar(position).unwrap(),
            scalar(cache_valid).unwrap(),
            cache,
        ];
        acoustic_outputs(outputs, &[1, 1, 1], &[1, 33, 32], shapes)
    };
    assert!(check_step(1, 33, 32).is_ok());
    assert!(check_step(2, 33, 32).is_err());
    assert!(check_step(1, 34, 32).is_err());
    assert!(check_step(1, 33, 31).is_err());

    for cache in [
        f32_tensor(&[2], vec![0.; 2]).unwrap(),
        f32_tensor(&[1, 2], vec![f32::NAN; 2]).unwrap(),
    ] {
        let outputs = vec![data(), scalar(1).unwrap(), cache];
        assert!(acoustic_outputs(outputs, &[1, 1, 1], &[1], shapes).is_err());
    }
}

pub(super) fn error_after_prior_delta_preserves_only_returned_output() {
    let faults = Arc::new(Faults::default());
    let engine = mock_engine(faults.clone());
    let mut a = engine.start_session(Ms160, Both).unwrap();
    let prior = a.push_pcm(&[0.; 2880], false, None).unwrap();
    assert_eq!(prior.raw.as_ref().unwrap().text, "alpha");
    faults.set(2, 0);
    assert!(matches!(
        a.push_pcm(&[0.; 2560], false, None),
        Err(GigasttError::Inference { .. })
    ));
    assert!(a.state.is_none());
    assert_eq!(prior.e2e.as_ref().unwrap().text, "alpha");
    assert!(engine.request.try_lock().is_some());
}

pub(super) fn wait_cancel_leaves_session_untouched_and_other_owner_runs() {
    use std::{sync::Barrier, time::Duration};
    let faults = Arc::new(Faults::default());
    let engine = mock_engine(faults.clone());
    let mut a = engine.start_session(Ms160, Both).unwrap();
    let mut b = engine.start_session(Ms320, Raw).unwrap();
    let reserved = engine.request.lock();
    let barrier = Barrier::new(2);
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let t = scope.spawn(|| {
            barrier.wait();
            a.push_pcm(&[0.; 320], true, Some(&cancel))
        });
        barrier.wait();
        // Keep the lease held throughout; cancellation, not acquisition,
        // must unblock the contender. No timing threshold is asserted.
        std::thread::sleep(Duration::from_millis(15));
        cancel.store(true, Ordering::Relaxed);
        assert!(matches!(t.join().unwrap(), Err(GigasttError::Cancelled)));
    });
    assert_eq!(a.state.as_ref().unwrap().samples, 0);
    assert!(faults.untouched_after(0));
    drop(reserved);
    assert!(b.push_pcm(&[0.; 320], true, None).is_ok());
    assert!(engine.request.try_lock().is_some());
}
