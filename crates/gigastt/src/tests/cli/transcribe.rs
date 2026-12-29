use super::*;
use clap::{CommandFactory, FromArgMatches};

isolated_env_test!(test_cli_transcribe_encoder_intra_threads_flag,
    [("GIGASTT_ENCODER_INTRA_THREADS", None)] => {
        let cli = Cli::parse_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--encoder-intra-threads",
            "3",
        ]);
        match cli.command {
            Commands::Transcribe(TranscribeArgs {
                encoder_intra_threads,
                ..
            }) => assert_eq!(encoder_intra_threads, Some(3)),
            _ => panic!("expected Transcribe"),
        }
    },
);

isolated_env_test!(test_cli_transcribe_file_window_concurrency_default,
    [("GIGASTT_FILE_WINDOW_CONCURRENCY", None)] => {
        let cli = Cli::parse_from(["gigastt", "transcribe", "audio.wav"]);
        match cli.command {
            Commands::Transcribe(TranscribeArgs {
                file_window_concurrency,
                ..
            }) => assert_eq!(file_window_concurrency, 1),
            _ => panic!("expected Transcribe"),
        }
    },
);

isolated_env_test!(test_cli_transcribe_file_window_concurrency_flag,
    [("GIGASTT_FILE_WINDOW_CONCURRENCY", None)] => {
        let cli = Cli::parse_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--file-window-concurrency",
            "2",
        ]);
        match cli.command {
            Commands::Transcribe(TranscribeArgs {
                file_window_concurrency,
                ..
            }) => assert_eq!(file_window_concurrency, 2),
            _ => panic!("expected Transcribe"),
        }
    },
);

#[test]
fn test_cli_transcribe_parsing() {
    let cli = Cli::parse_from(["gigastt", "transcribe", "audio.wav"]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            file,
            model,
            format,
            output,
            ..
        }) => {
            assert_eq!(file, "audio.wav");
            // No --model-variant → None (auto-detect from disk).
            assert_eq!(model.model_variant, None);
            assert_eq!(format, "txt");
            assert!(output.is_none());
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_format_and_output() {
    let cli = Cli::parse_from([
        "gigastt",
        "transcribe",
        "audio.wav",
        "--format",
        "srt",
        "-o",
        "out.srt",
    ]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            file,
            format,
            output,
            ..
        }) => {
            assert_eq!(file, "audio.wav");
            assert_eq!(format, "srt");
            assert_eq!(output, Some("out.srt".to_string()));
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_subtitle_options() {
    let cli = Cli::parse_from([
        "gigastt",
        "transcribe",
        "audio.wav",
        "--format",
        "vtt",
        "--max-chars-per-line",
        "60",
        "--max-words-per-line",
        "10",
        "--word-timestamps",
    ]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            format,
            max_chars_per_line,
            max_words_per_line,
            word_timestamps,
            ..
        }) => {
            assert_eq!(format, "vtt");
            assert_eq!(max_chars_per_line, Some(60));
            assert_eq!(max_words_per_line, Some(10));
            assert!(word_timestamps);
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_stereo_speakers_flag() {
    let cli = Cli::parse_from(["gigastt", "transcribe", "audio.wav", "--stereo-speakers"]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            stereo_speakers, ..
        }) => {
            assert!(stereo_speakers);
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_stereo_speakers_defaults_off() {
    let cli = Cli::parse_from(["gigastt", "transcribe", "audio.wav"]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            stereo_speakers, ..
        }) => {
            assert!(!stereo_speakers);
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_codec_flags() {
    let cli = Cli::parse_from([
        "gigastt",
        "transcribe",
        "call.ulaw",
        "--codec",
        "pcmu",
        "--sample-rate",
        "8000",
    ]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs {
            codec, sample_rate, ..
        }) => {
            assert_eq!(codec.as_deref(), Some("pcmu"));
            assert_eq!(sample_rate, Some(8000));
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_codec_requires_sample_rate() {
    // clap must reject `--codec` without `--sample-rate` before any engine
    // work happens.
    let result = Cli::try_parse_from(["gigastt", "transcribe", "call.ulaw", "--codec", "pcmu"]);
    assert!(result.is_err(), "--codec without --sample-rate must fail");
}

#[test]
fn test_cli_transcribe_sample_rate_alone_is_allowed() {
    // `--sample-rate` without `--codec` parses (it is simply unused), so
    // scripts can always append both flags uniformly.
    let cli = Cli::parse_from([
        "gigastt",
        "transcribe",
        "audio.wav",
        "--sample-rate",
        "8000",
    ]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs { codec, .. }) => assert!(codec.is_none()),
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_punctuation_off() {
    let cli = Cli::parse_from(["gigastt", "transcribe", "a.wav", "--punctuation", "off"]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs { punctuation, .. }) => {
            assert_eq!(punctuation, PunctuationMode::Off);
        }
        _ => panic!("expected Transcribe"),
    }
}

#[test]
fn test_cli_transcribe_itn_override() {
    let cli = Cli::parse_from(["gigastt", "transcribe", "a.wav", "--itn", "on"]);
    match cli.command {
        Commands::Transcribe(TranscribeArgs { itn, .. }) => assert_eq!(itn, ItnMode::On),
        _ => panic!("expected Transcribe"),
    }
}

isolated_env_test!(test_cli_transcribe_hotwords_flags,
    [("GIGASTT_HOTWORDS_FILE", Some("env.txt")), ("GIGASTT_HOTWORDS_DEFAULT", None),
     ("GIGASTT_HOTWORDS_BOOST", Some("3.5"))] => {
        for args in [
            &["gigastt", "transcribe", "a.wav"][..],
            &["gigastt", "transcribe-batch", "in", "out"],
            &["gigastt", "watch", "in", "out"],
        ] {
            let parse = |flags: &[&str]| match Cli::parse_from(args.iter().chain(flags).copied()).command {
                Commands::Transcribe(args) => args.hotwords,
                Commands::TranscribeBatch(args) => args.engine.hotwords,
                Commands::Watch(args) => args.engine.hotwords,
                _ => panic!("unexpected command"),
            };
            let opts = parse(&["--hotwords-file", "hw.txt"]);
            assert_eq!(opts.hotwords_file.as_deref(), Some("hw.txt"));
            assert!(!opts.hotwords_default);
            assert_eq!(opts.hotwords_boost, Some(3.5));
            let combined = parse(&["--hotwords-default", "--hotwords-boost", "7"]);
            assert_eq!(combined.hotwords_file.as_deref(), Some("env.txt"));
            assert!(combined.hotwords_default);
            assert_eq!(combined.hotwords_boost, Some(7.0));
        }
    },
);

isolated_env_test!(test_cli_transcribe_vad_and_itn_flags,
    [("GIGASTT_VAD", None), ("GIGASTT_ITN", None), ("GIGASTT_VAD_THRESHOLD", None)] => {
        let cli = Cli::parse_from([
            "gigastt",
            "transcribe",
            "a.wav",
            "--vad",
            "--vad-threshold",
            "0.6",
            "--itn",
            "off",
        ]);
        match cli.command {
            Commands::Transcribe(TranscribeArgs {
                vad,
                silero,
                itn,
                ..
            }) => {
                assert!(vad);
                assert_eq!(silero.vad_threshold, Some(0.6));
                assert_eq!(itn, ItnMode::Off);
            }
            _ => panic!("expected Transcribe"),
        }
    },
);

isolated_env_test!(test_cli_transcribe_diarization_default_and_explicit_flag,
    [
        ("GIGASTT_DIARIZATION", None),
        ("GIGASTT_STEREO_SPEAKERS", None),
        ("GIGASTT_CODEC", None),
    ] => {
        for (extra, expected) in [(vec![], false), (vec!["--diarization"], true)] {
            let mut argv = vec!["gigastt", "transcribe", "audio.wav"];
            argv.extend(extra);
            let matches = Cli::command().try_get_matches_from(argv).unwrap();
            let cli = Cli::from_arg_matches(&matches).unwrap();
            match cli.command {
                Commands::Transcribe(TranscribeArgs { diarization, .. }) => assert_eq!(diarization, expected),
                _ => panic!("expected Transcribe"),
            }
            let result = crate::transcribe_cmd::validate_diarization_options(&matches, false);
            if expected && !cfg!(feature = "diarization") {
                assert!(matches!(
                    result,
                    Err(gigastt_core::error::GigasttError::InvalidInput { .. })
                ));
            } else {
                assert!(result.is_ok());
            }
        }
    },
);

isolated_env_test!(test_cli_transcribe_diarization_env,
    [("GIGASTT_DIARIZATION", Some("true"))] => {
        let cli = Cli::parse_from(["gigastt", "transcribe", "audio.wav"]);
        match cli.command {
            Commands::Transcribe(TranscribeArgs { diarization, .. }) => assert!(diarization),
            _ => panic!("expected Transcribe"),
        }
    },
);

isolated_env_test!(test_cli_transcribe_diarization_rejects_unsupported_combinations,
    [
        ("GIGASTT_DIARIZATION", None),
        ("GIGASTT_STEREO_SPEAKERS", None),
        ("GIGASTT_CODEC", None),
        ("GIGASTT_MODEL_FAMILY", None),
        ("GIGASTT_MODEL_HEAD", None),
        ("GIGASTT_MODEL_PRECISION", None),
        ("GIGASTT_TRANSCRIPT_STYLE", None),
        ("GIGASTT_LANGUAGE_HINT", None),
        ("GIGASTT_V4_MKL_RUNTIME_DIR", None),
    ] => {
        use gigastt_core::error::GigasttError;

        for (extra, expected) in [
            (vec!["--stereo-speakers"], "mutually exclusive"),
            (vec!["--codec", "pcmu", "--sample-rate", "8000"], "without --codec"),
        ] {
            let mut argv = vec!["gigastt", "transcribe", "audio.wav", "--diarization"];
            argv.extend(extra);
            let matches = Cli::command().try_get_matches_from(argv).unwrap();
            let error = crate::transcribe_cmd::validate_diarization_options(&matches, false)
                .unwrap_err();
            assert!(matches!(error, GigasttError::InvalidInput { message } if message.contains(expected)));
        }

        for family in ["gigaam_v4", "gigaam_multilingual_v2"] {
            let matches = Cli::command().try_get_matches_from([
                "gigastt", "transcribe", "audio.wav", "--diarization",
                "--model-family", family,
                "--model-head", "rnnt", "--model-precision", "fp32",
                "--transcript-style", "raw", "--v4-mkl-runtime-dir", "unused",
            ]).unwrap();
            let cli = Cli::from_arg_matches(&matches).unwrap();
            let selection = cli.family.resolve().unwrap();
            let error = crate::transcribe_cmd::validate_diarization_options(&matches, selection.is_some())
                .unwrap_err();
            assert!(matches!(error, GigasttError::InvalidInput { message } if message.contains("legacy file profiles only")));
        }
    },
);
