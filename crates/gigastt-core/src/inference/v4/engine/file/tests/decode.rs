use super::*;

fn decode_both(
    bytes: Bytes,
    limit: Option<f64>,
    cancel: Option<&AtomicBool>,
) -> [Result<Vec<f32>, GigasttError>; 2] {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("audio.wav");
    std::fs::write(&path, &bytes).unwrap();
    [
        Input::Path(&path).full(limit, cancel),
        Input::Bytes(bytes).full(limit, cancel),
    ]
}

#[test]
fn test_v4_native_file_decode_exact_pcm_and_typed_budget() {
    let samples = [0.25; 320];
    let wav = Bytes::from(audio::encode_wav_pcm16(&samples, 16_000));
    for limit in [None, Some(0.02)] {
        for result in decode_both(wav.clone(), limit, None) {
            assert_eq!(result.unwrap(), samples);
        }
    }
    let over = audio::encode_wav_pcm16(&vec![0.0; 480_001], 16_000);
    for (bytes, limit, expected) in [(wav, Some(0.01), 0.01), (Bytes::from(over), None, 30.0)] {
        for result in decode_both(bytes, limit, None) {
            assert!(matches!(
                result,
                Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == expected
            ));
        }
    }
}

#[test]
fn test_v4_native_file_and_bytes_decode_match() {
    let invalid = Bytes::from_static(b"invalid audio");
    for result in decode_both(invalid.clone(), None, None) {
        assert!(matches!(result, Err(GigasttError::InvalidAudio { .. })));
    }
    for result in decode_both(invalid.clone(), Some(0.0), None) {
        assert!(matches!(result, Err(GigasttError::InvalidInput { .. })));
    }
    for result in decode_both(invalid, Some(0.0), Some(&AtomicBool::new(true))) {
        assert!(matches!(result, Err(GigasttError::Cancelled)));
    }
}
