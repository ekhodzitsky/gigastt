use super::*;

#[test]
fn test_v4_file_limit_never_exceeds_full_context() {
    assert_eq!(effective_limit(None, FULL_CONTEXT_SECONDS).unwrap(), 30.0);
    assert_eq!(
        effective_limit(Some(50.0), FULL_CONTEXT_SECONDS).unwrap(),
        30.0
    );
    assert_eq!(
        effective_limit(Some(1.25), FULL_CONTEXT_SECONDS).unwrap(),
        1.25
    );
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            effective_limit(Some(limit), FULL_CONTEXT_SECONDS),
            Err(GigasttError::InvalidInput { .. })
        ));
    }
}

#[test]
fn test_v4_vad_bounded_bytes_and_cancel() {
    let ceiling = GIGAAM_VAD_MAX_INPUT_SECONDS as f64;
    let samples = vec![0.25; crate::inference::v4::GIGAAM_VAD_MAX_INPUT_SAMPLES];
    let wav = Bytes::from(audio::encode_wav_pcm16(&samples, 16_000));
    let decoded = Input::Bytes(wav.clone())
        .decode(None, ceiling, None)
        .unwrap();
    assert_eq!(decoded.len(), samples.len());
    assert!(decoded.iter().all(|&sample| sample == 0.25));
    assert!(matches!(
        Input::Bytes(wav.clone()).decode(Some(60.0), ceiling, None),
        Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 60.0
    ));
    let over = Bytes::from(audio::encode_wav_pcm16(
        &vec![0.0; samples.len() + 1],
        16_000,
    ));
    assert!(matches!(
        Input::Bytes(over).decode(Some(200.0), ceiling, None),
        Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == ceiling
    ));
    assert!(matches!(
        Input::Bytes(wav).decode(None, ceiling, Some(&AtomicBool::new(true))),
        Err(GigasttError::Cancelled)
    ));
}
