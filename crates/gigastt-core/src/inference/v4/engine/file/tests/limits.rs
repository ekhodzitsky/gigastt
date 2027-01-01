use super::*;
use GigasttError::AudioTooLong;

#[test]
fn test_v4_file_limit_never_exceeds_full_context() -> Result<(), GigasttError> {
    for (limit, expected) in [(None, 30.), (Some(50.), 30.), (Some(1.25), 1.25)] {
        assert_eq!(effective_limit(limit, FULL_CONTEXT_SECONDS)?, expected);
    }
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = effective_limit(Some(limit), FULL_CONTEXT_SECONDS);
        assert!(matches!(result, Err(GigasttError::InvalidInput { .. })));
    }
    Ok(())
}

#[test]
fn test_v4_vad_bounded_bytes_and_cancel() -> anyhow::Result<()> {
    let max_samples = crate::inference::v4::GIGAAM_VAD_MAX_INPUT_SAMPLES;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("audio.wav");
    let cancelled = AtomicBool::new(true);
    let cases = [(0, 60., 60., None), (1, 200., 120., Some(f64::NAN))];
    for (extra, limit, cap, cancel_limit) in cases {
        let samples = vec![0.25; max_samples + extra];
        let wav = Bytes::from(audio::encode_wav_pcm16(&samples, 16_000));
        std::fs::write(&path, &wav)?;
        let inputs = || [Input::Path(&path), Input::Bytes(wav.clone())];
        if extra == 0 {
            for input in inputs() {
                assert!(input.vad(None, None)? == samples);
            }
        }
        for input in inputs() {
            let got = input.vad(Some(limit), None);
            assert!(matches!(got, Err(AudioTooLong { limit_secs, .. }) if limit_secs == cap));
        }
        for input in inputs() {
            let result = input.vad(cancel_limit, Some(&cancelled));
            assert!(matches!(result, Err(GigasttError::Cancelled)));
        }
    }
    Ok(())
}
