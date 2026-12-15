use super::*;

#[test]
fn test_v4_native_file_decode_exact_pcm_and_typed_budget() {
    let samples = vec![0.25; 320];
    let wav = audio::encode_wav_pcm16(&samples, 16_000);
    let actual = decode_bytes(Bytes::from(wav.clone()), None, None).unwrap();
    assert_eq!(actual, samples);
    assert!(matches!(
        decode_bytes(Bytes::from(wav), Some(0.01), None),
        Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 0.01
    ));
    let over = audio::encode_wav_pcm16(&vec![0.0; 480_001], 16_000);
    assert!(matches!(
        decode_bytes(Bytes::from(over), None, None),
        Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 30.0
    ));
    assert!(matches!(
        decode_bytes(Bytes::from_static(b"invalid audio"), None, None),
        Err(GigasttError::InvalidAudio { .. })
    ));
}

#[test]
fn test_v4_native_file_and_bytes_decode_match() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("audio.wav");
    let wav = audio::encode_wav_pcm16(&[0.25; 320], 16_000);
    std::fs::write(&path, &wav).unwrap();
    assert_eq!(
        decode_file(&path, None, None).unwrap(),
        decode_bytes(Bytes::from(wav), None, None).unwrap()
    );
}
