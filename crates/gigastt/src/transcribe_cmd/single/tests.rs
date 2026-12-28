use super::*;

#[test]
fn test_raw_telephony_matches_pcm16_wav_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("clip.ulaw");
    let bytes = (0..=255u8).collect::<Vec<_>>().repeat(8);
    std::fs::write(&file, &bytes).unwrap();
    let raw = audio::decode_telephony_raw(&bytes, audio::TelephonyCodec::Pcmu, 8000).unwrap();
    let wav = audio::encode_wav_pcm16(&raw, 16000);
    let expected = audio::decode_audio_bytes(&wav).unwrap();
    let codec = raw_codec("ulaw", Some(8000)).unwrap();
    let samples = telephony_samples(file.to_str().unwrap(), codec).unwrap();
    assert_ne!(raw, expected);
    assert_eq!(samples, expected);
}

#[test]
fn test_raw_telephony_validates_codec_and_rate_before_reading_file() {
    for (codec, rate, message) in [
        ("other", Some(8000), "unsupported codec"),
        ("pcmu", None, "--sample-rate is required"),
        ("g722", Some(44100), "g722 decodes to 16 kHz"),
    ] {
        let error = raw_codec(codec, rate).unwrap_err();
        assert!(error.to_string().contains(message));
    }
}

#[test]
fn test_diarization_requires_positive_confirmation_and_preserves_limits() {
    use DiarizationOutcome::*;
    require_diarization(Some(Applied)).unwrap();
    for outcome in [None, Some(Failed)] {
        assert!(matches!(
            require_diarization(outcome),
            Err(GigasttError::Inference { .. })
        ));
    }
    assert!(matches!(
        require_diarization(Some(NoSpeakerModel)),
        Err(GigasttError::InvalidInput { .. })
    ));
    let over_limit = DurationCeiling {
        input_secs: 1800.5,
        ceiling_secs: 1800.0,
    };
    assert!(matches!(
        require_diarization(Some(over_limit)),
        Err(GigasttError::AudioTooLong {
            observed_secs: 1800.5,
            limit_secs: 1800.0
        })
    ));
}
