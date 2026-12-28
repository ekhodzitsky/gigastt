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

#[test]
fn test_output_aliases_and_replacement_during_transcription_preserve_audio() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("audio.wav");
    let transcript = dir.path().join("transcript");
    let (input, output) = (audio.to_str().unwrap(), transcript.to_str().unwrap());
    fs::write(input, "recording").unwrap();
    fs::write(output, "old transcript").unwrap();
    let checked = || Some(check_output(input, output).unwrap());
    write_output(output, checked(), "new").unwrap();
    assert_eq!(fs::read(output).unwrap(), b"new");
    let original = checked();
    fs::remove_file(output).unwrap();
    fs::hard_link(input, output).unwrap();
    let relative = dir.path().join("./audio.wav");
    for path in [input, relative.to_str().unwrap(), output] {
        let error = check_output(input, path).unwrap_err();
        assert!(error.to_string().contains("--output"));
    }
    assert!(write_output(output, original, "text").is_err());
    #[cfg(unix)]
    {
        fs::remove_file(output).unwrap();
        std::os::unix::fs::symlink(input, output).unwrap();
        assert!(check_output(input, output).is_err());
    }
    assert_eq!(fs::read(input).unwrap(), b"recording");
}
