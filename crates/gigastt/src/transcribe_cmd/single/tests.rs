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
fn test_renamed_recording_allows_distinct_output_only() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("input.wav");
    let moved = dir.path().join("archive.wav");
    let result = dir.path().join("result.json");
    let (input, output) = (audio.to_str().unwrap(), result.to_str().unwrap());
    fs::write(input, "audio").unwrap();
    let checked = || Some(check_output(input, output).unwrap());
    let (guard, race, unexpected) = (checked(), checked(), checked());
    #[cfg(unix)]
    let (denied, dangling) = (checked(), checked());
    fs::rename(input, &moved).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(input, input).unwrap();
        assert!(write_output(output, denied, "bad").is_err());
        assert!(!result.exists());
        fs::remove_file(input).unwrap();
        symlink(input, output).unwrap();
        assert!(write_output(output, dangling, "bad").is_err());
        assert!(result.is_symlink() && !audio.exists());
        fs::remove_file(output).unwrap();
    }
    write_output(output, guard, "{}").unwrap();
    assert!(write_output(output, unexpected, "bad").is_err());
    fs::hard_link(output, input).unwrap();
    assert!(write_output(output, race, "bad").is_err());
    assert_eq!(fs::read(output).unwrap(), b"{}");
    assert_eq!(fs::read(moved).unwrap(), b"audio");
}

#[test]
fn test_output_aliases_and_replacement_during_transcription_preserve_audio() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = |name: &str| dir.path().join(name).display().to_string();
    let (input, output) = (&path("audio.wav"), &path("transcript"));
    fs::write(input, "recording")?;
    fs::write(output, "old transcript")?;
    let checked = || check_output(input, output).map(Some);
    write_output(output, checked()?, "new")?;
    assert_eq!(fs::read(output)?, b"new");
    let (regular, hard, _link) = (checked()?, checked()?, checked()?);
    fs::rename(output, dir.path().join("previous"))?;
    fs::write(output, "unrelated")?;
    assert!(write_output(output, regular, "bad").is_err());
    assert_eq!(fs::read(output)?, b"unrelated");
    fs::remove_file(output)?;
    fs::hard_link(input, output)?;
    for path in [input, &path("./audio.wav"), output] {
        let error = check_output(input, path).unwrap_err();
        assert!(error.to_string().contains("--output"));
    }
    assert!(write_output(output, hard, "bad").is_err());
    #[cfg(unix)]
    {
        fs::remove_file(output)?;
        std::os::unix::fs::symlink(input, output)?;
        assert!(checked().is_err() && write_output(output, _link, "bad").is_err());
    }
    assert_eq!(fs::read(input)?, b"recording");
    Ok(())
}
