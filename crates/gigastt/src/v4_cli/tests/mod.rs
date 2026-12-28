//! Keep CLI process-isolated test paths stable for exact child invocations.
use super::PackHead;
use clap::Parser;

mod directory;
mod vad;

crate::test_env::isolated_env_test!(test_versioned_profiles_allow_unambiguous_defaults,
    [("GIGASTT_MODEL_PRECISION", None), ("GIGASTT_LANGUAGE_HINT", None), ("GIGASTT_MODEL_HEAD", None)] => {
        let profile = |family, options: &[&str]| {
            let args = [
                "gigastt", "serve", "--offline", "--model-family", family,
                "--transcript-style", "raw", "--v4-mkl-runtime-dir", "/tmp/mkl",
            ];
            crate::Cli::try_parse_from(args.iter().chain(options))
        };
        let multilingual = "gigaam_multilingual_v2";
        for (family, head) in [("gigaam_v4", "rnnt"), ("gigaam_v4", "ctc"), (multilingual, "rnnt")] {
            let required = ["--model-head", head];
            let implicit = profile(family, if family == multilingual { &[] } else { &required }).unwrap();
            let explicit = profile(family, &["--model-head", head, "--model-precision", "fp32"]).unwrap();
            assert!(implicit.offline);
            let implicit = implicit.family.resolve().unwrap().unwrap();
            let explicit = explicit.family.resolve().unwrap().unwrap();
            assert_eq!(implicit.head, explicit.head);
            assert_eq!(implicit.style, explicit.style);
            assert_eq!(implicit.mkl_dir, explicit.mkl_dir);
            assert_eq!(implicit.multilingual_hint.is_some(), family == multilingual);
            assert!(profile(family, &["--model-head", head, "--model-precision", "int8"]).is_err());
        }
        assert!(profile("gigaam_v4", &[]).unwrap().family.resolve().is_err());
        assert!(profile(multilingual, &["--model-head", "ctc"]).unwrap().family.resolve().is_err());
        use clap::CommandFactory;
        for name in ["transcribe-batch", "watch"] {
            let args = crate::Cli::command().try_get_matches_from([
                "gigastt", name, "in", "out", "--offline", "--model-family", multilingual,
                "--transcript-style", "raw", "--v4-mkl-runtime-dir", "mkl",
            ]).unwrap();
            let error = super::validate_command(&args).unwrap_err();
            assert!(error.to_string().contains("explicit --model-dir"), "{name}: {error}");
        }
    },
    [("GIGASTT_MODEL_PRECISION", Some("int8"))] => {
        assert!(crate::Cli::try_parse_from(["gigastt", "serve", "--model-family", "gigaam_v4"]).is_err());
    },
);

#[test]
fn test_ctc_requires_explicit_selection_and_preserves_rnnt() {
    for (name, expected) in [("ctc", PackHead::Ctc), ("rnnt", PackHead::Rnnt)] {
        let cli = crate::Cli::try_parse_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--model-family",
            "gigaam_v4",
            "--model-head",
            name,
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
        ])
        .unwrap();
        assert_eq!(cli.family.resolve().unwrap().unwrap().head, expected);
    }
}

#[test]
fn test_multilingual_ctc_is_not_an_available_profile() {
    let cli = crate::Cli::try_parse_from(
        "gigastt transcribe audio.wav --model-family gigaam_multilingual_v2 \
         --model-head ctc --model-precision fp32 --transcript-style raw \
         --v4-mkl-runtime-dir /tmp/mkl --language-hint ru-en"
            .split_whitespace(),
    )
    .unwrap();
    assert!(cli.family.resolve().is_err());
}

crate::test_env::isolated_env_test!(test_multilingual_file_profile_admits_explicit_streaming_selection_but_not_v4_pack,
    [("GIGASTT_ENCODER_INTRA_THREADS", None), ("GIGASTT_MODEL_HEAD", None), ("GIGASTT_MODEL_PRECISION", None)] => {
        use clap::CommandFactory;
        let args = crate::Cli::command()
            .try_get_matches_from([
                "gigastt",
                "serve",
                "--model-family",
                "gigaam_multilingual_v2",
                "--model-dir",
                "multilingual",
                "--transcript-style",
                "raw",
                "--v4-mkl-runtime-dir",
                "mkl",
                "--v4-streaming-model-dir",
                "v4",
            ])
            .unwrap();
        let selection = super::validate_command(&args);
        if cfg!(v4_inference) {
            assert!(selection.is_ok());
        } else {
            assert!(
                selection
                    .unwrap_err()
                    .to_string()
                    .contains("requires a GNU Linux x86-64 build with --features v4-mkl")
            );
        }
        let full = include_str!("../../../../../models/templates/gigaam-multilingual-v2.toml");
        assert!(gigastt_core::model::MultilingualStreamingPackDescriptor::parse(full).is_err());
        let streaming =
            include_str!("../../../../../models/templates/gigaam-multilingual-v2-streaming.toml");
        let wrong_family = streaming.replace("gigaam_multilingual_v2", "gigaam_v4");
        assert!(
            gigastt_core::model::MultilingualStreamingPackDescriptor::parse(&wrong_family).is_err()
        );
    },
);

#[test]
fn test_multilingual_cli_requires_explicit_profile_for_language_hint() {
    let parse = |family| {
        crate::Cli::try_parse_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--model-family",
            family,
            "--model-head",
            "rnnt",
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
            "--language-hint",
            "ru-en",
        ])
        .expect("valid options")
    };
    let configured = parse("gigaam_multilingual_v2");
    let selected = configured.family.resolve().unwrap().unwrap();
    assert_eq!(
        selected.multilingual_hint.unwrap().as_vector()[1..3],
        [0.5, 0.5]
    );
    for family in ["gigaam_v3", "gigaam_v4"] {
        assert!(parse(family).family.resolve().is_err());
    }
}

#[test]
fn test_v4_requires_explicit_full_profile_and_rejects_conflicts() {
    let cli = crate::Cli::try_parse_from([
        "gigastt",
        "transcribe",
        "audio.wav",
        "--model-family",
        "gigaam_v4",
    ])
    .unwrap();
    assert!(cli.family.resolve().is_err());
    let cli = crate::Cli::try_parse_from([
        "gigastt",
        "transcribe",
        "audio.wav",
        "--model-precision",
        "fp32",
    ])
    .unwrap();
    assert!(cli.family.resolve().is_err());
    let cli = crate::Cli::try_parse_from(["gigastt", "transcribe", "audio.wav"]).unwrap();
    assert!(cli.family.resolve().unwrap().is_none());
}

crate::test_env::isolated_env_test!(test_v4_metrics_cli_configuration,
    [
        ("GIGASTT_METRICS", None),
        ("GIGASTT_METRICS_LISTEN", None),
    ] => {
        use clap::CommandFactory;
        let supported = cfg!(v4_inference);
        for (family, head) in [
            ("gigaam_v4", "rnnt"),
            ("gigaam_v4", "ctc"),
            ("gigaam_multilingual_v2", "rnnt"),
        ] {
            let base = [
                "gigastt", "serve", "--model-dir", "pack", "--model-family", family,
                "--model-head", head, "--transcript-style", "raw", "--model-precision", "fp32",
                "--v4-mkl-runtime-dir", "mkl",
            ];
            for extras in [
                vec![],
                vec!["--metrics"],
                vec!["--metrics", "--metrics-listen", "127.0.0.1:9100"],
                vec!["--metrics", "--metrics-listen", "[::1]:9100"],
                vec!["--metrics-listen", "0.0.0.0:9100"],
            ] {
                let argv = [&base[..], &extras[..]].concat();
                let matches = crate::Cli::command().try_get_matches_from(argv).unwrap();
                let result = super::validate_command(&matches);
                if supported {
                    assert!(result.is_ok(), "{extras:?}: {result:?}");
                } else {
                    assert!(result.unwrap_err().to_string().contains("GNU Linux"));
                }
            }
            let argv = [&base[..], &["--metrics", "--metrics-listen", "0.0.0.0:9100", "--bind-all"]].concat();
            let matches = crate::Cli::command().try_get_matches_from(argv).unwrap();
            assert!(super::validate_command(&matches).unwrap_err().to_string().contains("loopback"));
        }
    },
);

#[test]
fn test_v4_command_rejects_conflicting_legacy_options() {
    use clap::CommandFactory;
    for extra in [
        vec!["--vad"],
        vec!["--punctuation", "auto"],
        vec!["--hotwords-file", "words.txt"],
        vec!["--model-variant", "rnnt"],
        vec!["--encoder-intra-threads", "2"],
        vec!["--stereo-speakers"],
    ] {
        let mut argv = vec![
            "gigastt",
            "transcribe",
            "audio.wav",
            "--model-family",
            "gigaam_v4",
            "--model-head",
            "rnnt",
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
        ];
        argv.extend(extra);
        let m = crate::Cli::command().try_get_matches_from(argv).unwrap();
        let err = super::validate_command(&m).unwrap_err().to_string();
        assert!(!err.contains("GNU Linux"), "{err}");
    }
}

#[test]
fn test_v4_rejects_multiple_request_slots() {
    use clap::CommandFactory;
    let m = crate::Cli::command()
        .try_get_matches_from([
            "gigastt",
            "serve",
            "--model-family",
            "gigaam_v4",
            "--model-head",
            "rnnt",
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
            "--pool-size",
            "2",
        ])
        .unwrap();
    assert!(
        super::validate_command(&m)
            .unwrap_err()
            .to_string()
            .contains("one request slot")
    );
}

#[test]
fn test_v4_explicit_raw_profile_requires_supported_build() {
    use clap::CommandFactory;
    let m = crate::Cli::command()
        .try_get_matches_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--model-family",
            "gigaam_v4",
            "--model-head",
            "rnnt",
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
        ])
        .unwrap();
    let result = super::validate_command(&m);
    assert_eq!(result.is_ok(), cfg!(v4_inference));
}

crate::test_env::isolated_env_test!(test_v4_only_portable_accepts_missing_runtime,
    [("GIGASTT_V4_MKL_RUNTIME_DIR", None), ("GIGASTT_LANGUAGE_HINT", None),
     ("GIGASTT_MODEL_PRECISION", None)] => {
        let args = ["gigastt", "transcribe", "clip.wav", "--model-family", "gigaam_v4",
            "--model-head", "rnnt", "--transcript-style", "raw"];
        let resolved = crate::Cli::try_parse_from(args).unwrap().family.resolve();
        if cfg!(feature = "v4-portable") {
            assert!(resolved.unwrap().unwrap().mkl_dir.is_none());
        } else {
            assert!(resolved.err().unwrap().to_string().contains("--v4-mkl-runtime-dir"));
        }
        let explicit = crate::Cli::try_parse_from(args.into_iter().chain([
            "--v4-mkl-runtime-dir", "/missing/mkl"
        ])).unwrap().family.resolve().unwrap().unwrap();
        assert_eq!(explicit.mkl_dir.as_deref(), Some(std::path::Path::new("/missing/mkl")));
        assert_eq!(cfg!(v4_inference), cfg!(any(feature = "v4-portable", all(
            feature = "v4-mkl", target_os = "linux", target_arch = "x86_64", target_env = "gnu"
        ))));
    },
);
