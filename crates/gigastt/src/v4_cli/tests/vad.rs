const OFFLINE_TRANSCRIPTION_COMMANDS: [(&str, &[&str]); 3] = [
    ("transcribe", &["audio.wav"]),
    ("transcribe-batch", &["input", "output"]),
    ("watch", &["input", "output"]),
];

crate::test_env::isolated_env_test!(test_v4_server_file_vad_profile,
    [
        ("GIGASTT_V4_FILE_VAD_MODEL", None),
        ("GIGASTT_MAX_AUDIO_SECS", None),
        ("GIGASTT_ENCODER_INTRA_THREADS", None),
    ] => {
        use clap::{CommandFactory, FromArgMatches};

        fn validate(argv: &[&str]) -> anyhow::Result<()> {
            let matches = crate::Cli::command().try_get_matches_from(argv)?;
            let cli = crate::Cli::from_arg_matches(&matches)?;
            let selection = cli.family.resolve()?;
            crate::v4_cli::validate_requested_profile(&matches, selection.as_ref())
        }

        let flags = ["--v4-file-vad-model", "vad.onnx"];
        let mut legacy = vec!["gigastt", "serve"];
        legacy.extend(flags);
        assert!(validate(&legacy).unwrap_err().to_string().contains("requires explicit raw"));

        let file = ["gigastt", "transcribe", "audio.wav", "--v4-file-vad-model", "vad.onnx"];
        assert!(crate::Cli::command().try_get_matches_from(file).is_err());

        for (family, head, style) in [
            ("gigaam_v4", "rnnt", "raw"),
            ("gigaam_v4", "rnnt", "e2e"),
            ("gigaam_v4", "ctc", "raw"),
            ("gigaam_multilingual_v2", "rnnt", "raw"),
        ] {
            let mut argv = vec![
                "gigastt", "serve", "--model-dir", "pack", "--model-family", family,
                "--model-head", head, "--transcript-style", style, "--model-precision", "fp32",
                "--v4-mkl-runtime-dir", "mkl",
            ];
            if (family, head, style) == ("gigaam_v4", "rnnt", "raw") {
                let plain = [&argv[..], &["--max-audio-secs", "31"]].concat();
                assert!(validate(&plain).unwrap_err().to_string().contains("at most 30 seconds"));
                argv.extend(flags);
                for limit in ["0", "31", "120"] {
                    let args = [&argv[..], &["--max-audio-secs", limit]].concat();
                    let result = validate(&args);
                    if cfg!(v4_inference) {
                        assert!(result.is_ok(), "{limit}: {result:?}");
                    } else {
                        assert!(result.unwrap_err().to_string().contains("GNU Linux"));
                    }
                }
                let over = [&argv[..], &["--max-audio-secs", "121"]].concat();
                assert!(validate(&over).unwrap_err().to_string().contains("at most 120 seconds"));
            } else {
                argv.extend(flags);
                assert!(validate(&argv).unwrap_err().to_string().contains("requires explicit raw"));
            }
        }
    },
);

#[cfg(v4_inference)]
#[tokio::test]
async fn test_v4_server_file_vad_missing_sidecar_fails_startup() {
    use gigastt_core::{error::GigasttError, model::TranscriptStyle};

    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing-vad.onnx");
    let error = crate::v4_cli::serve(
        crate::v4_cli::V4Selection {
            head: crate::v4_cli::PackHead::Rnnt,
            style: TranscriptStyle::Raw,
            mkl_dir: Some(dir.path().to_owned()),
            multilingual_hint: None,
        },
        crate::v4_cli::ServerModels {
            model_dir: Some(dir.path().join("file-pack")),
            file_vad_model: Some(missing.clone()),
            streaming_dir: None,
            future_context_ms: 320,
        },
        gigastt::server::ServerConfig::local(0),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error.downcast_ref::<GigasttError>(), Some(GigasttError::ModelLoad { path, .. }) if path == &missing.display().to_string())
    );
}

#[test]
fn test_gigaam_vad_flag_is_offline_transcription_only() {
    use clap::CommandFactory;
    use std::path::PathBuf;

    for (command, inputs) in OFFLINE_TRANSCRIPTION_COMMANDS {
        let cli = crate::Cli::command();
        let m = cli
            .clone()
            .try_get_matches_from(
                ["gigastt", command]
                    .into_iter()
                    .chain(inputs.iter().copied())
                    .chain(["--v4-gigaam-vad-model", "vad.onnx"]),
            )
            .expect("optional GigaAM VAD flag belongs to offline transcription");
        assert_eq!(
            m.subcommand_matches(command)
                .unwrap()
                .get_one::<PathBuf>("v4_gigaam_vad_model"),
            Some(&PathBuf::from("vad.onnx"))
        );
        let option = cli
            .find_subcommand(command)
            .unwrap()
            .get_arguments()
            .find(|a| a.get_id() == "v4_gigaam_vad_model")
            .unwrap();
        assert_eq!(
            option.get_env(),
            Some(std::ffi::OsStr::new("GIGASTT_V4_GIGAAM_VAD_MODEL"))
        );
    }
    assert!(
        crate::Cli::command()
            .try_get_matches_from(["gigastt", "serve", "--v4-gigaam-vad-model", "vad.onnx"])
            .is_err()
    );
}

crate::test_env::isolated_env_test!(test_gigaam_vad_only_accepts_explicit_raw_fp32_profile,
    [
        ("GIGASTT_V4_GIGAAM_VAD_MODEL", None),
        ("GIGASTT_ENCODER_INTRA_THREADS", None),
        ("GIGASTT_BATCH_DELETE_SOURCE", None),
        ("GIGASTT_BATCH_MOVE_TO", None),
    ] => {
        use clap::{CommandFactory, FromArgMatches};

        fn parsed(args: &[&str]) -> anyhow::Result<()> {
            let m = crate::Cli::command().try_get_matches_from(args)?;
            let cli = crate::Cli::from_arg_matches(&m)?;
            let found = cli.family.resolve()?;
            crate::v4_cli::validate_requested_profile(&m, found.as_ref())
        }

        let supported_build = cfg!(v4_inference);
        for (command, inputs) in OFFLINE_TRANSCRIPTION_COMMANDS {
            let base = [&["gigastt", command], inputs].concat();
            assert!(parsed(&base).is_ok());
            let sidecar = [&base[..], &["--v4-gigaam-vad-model", "vad.onnx"]].concat();
            assert!(
                parsed(&sidecar)
                    .unwrap_err()
                    .to_string()
                    .contains("GigaAM VAD requires explicit")
            );

            let profile = |family, head, style| {
                [
                    &sidecar[..],
                    &[
                        "--model-family",
                        family,
                        "--model-head",
                        head,
                        "--model-precision",
                        "fp32",
                        "--transcript-style",
                        style,
                        "--v4-mkl-runtime-dir",
                        "mkl",
                        "--model-dir",
                        "pack",
                    ],
                ]
                .concat()
            };

            let raw = profile("gigaam_v4", "rnnt", "raw");
            assert_eq!(parsed(&raw).is_ok(), supported_build, "{command}");
            for (family, head, style) in [
                ("gigaam_v4", "rnnt", "e2e"),
                ("gigaam_v4", "ctc", "raw"),
                ("gigaam_multilingual_v2", "rnnt", "raw"),
            ] {
                assert!(
                    parsed(&profile(family, head, style))
                        .unwrap_err()
                        .to_string()
                        .contains("GigaAM VAD requires explicit"),
                    "{command}: {family}/{head}/{style}"
                );
            }
            let legacy_vad = [&raw[..], &["--vad"]].concat();
            assert!(
                parsed(&legacy_vad)
                    .unwrap_err()
                    .to_string()
                    .contains("hotwords or VAD")
            );
            if command != "transcribe" {
                let delete = [&raw[..], &["--delete-source"]].concat();
                assert!(
                    parsed(&delete)
                        .unwrap_err()
                        .to_string()
                        .contains("Omit --delete-source")
                );
                let archive = [&raw[..], &["--move-to", "archive"]].concat();
                assert_eq!(parsed(&archive).is_ok(), supported_build, "{command}");
                let legacy_delete = [&base[..], &["--delete-source"]].concat();
                assert!(parsed(&legacy_delete).is_ok(), "{command}");
            }
        }
    },
);

crate::test_env::isolated_env_test!(test_gigaam_vad_directory_environment,
    [("GIGASTT_V4_GIGAAM_VAD_MODEL", Some("vad.onnx"))] => {
        use clap::CommandFactory;
        use std::path::PathBuf;

        for command in ["transcribe-batch", "watch"] {
            let matches = crate::Cli::command()
                .try_get_matches_from(["gigastt", command, "input", "output"])
                .unwrap();
            assert_eq!(
                matches.subcommand_matches(command).unwrap().get_one::<PathBuf>("v4_gigaam_vad_model"),
                Some(&PathBuf::from("vad.onnx")),
            );
            assert!(
                crate::v4_cli::validate_requested_profile(&matches, None)
                    .unwrap_err()
                    .to_string()
                    .contains("GigaAM VAD requires explicit")
            );
        }
    },
);

#[test]
fn test_live_only_requires_native_pack_and_rejects_file_flags() {
    use clap::Parser;
    let base = ["gigastt", "serve", "--streaming-only"];
    assert!(crate::Cli::try_parse_from(base).is_err());
    let args = [base.as_slice(), &["--v4-streaming-model-dir", "native"]].concat();
    assert!(crate::Cli::try_parse_from(&args).is_ok());
    for flag in [
        &["--enable-jobs"][..],
        &["--model-dir", "files"],
        &["--v4-file-vad-model", "vad"],
    ] {
        assert!(crate::Cli::try_parse_from([args.as_slice(), flag].concat()).is_err());
    }
}
