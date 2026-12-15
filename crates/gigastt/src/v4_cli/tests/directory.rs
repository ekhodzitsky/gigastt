crate::test_env::isolated_env_test!(test_v4_directory_profiles,
    [("GIGASTT_V4_GIGAAM_VAD_MODEL", None), ("GIGASTT_ENCODER_INTRA_THREADS", None), ("GIGASTT_LANGUAGE_HINT", None)] => {
        use clap::{CommandFactory, FromArgMatches};
        fn validate_profile(command: &str, profile: (&str, &str, &str), extras: &[&str]) -> anyhow::Result<()> {
            let (family, head, style) = profile;
            let mut argv = vec![
                "gigastt", command, "input", "output",
                "--model-family", family,
                "--model-head", head,
                "--model-precision", "fp32",
                "--transcript-style", style,
                "--v4-mkl-runtime-dir", "mkl",
            ];
            argv.extend_from_slice(extras);
            let matches = crate::Cli::command().try_get_matches_from(argv)?;
            let cli = crate::Cli::from_arg_matches(&matches)?;
            let selection = cli.family.resolve()?;
            crate::v4_cli::validate_requested_profile(&matches, selection.as_ref())
        }
        let supported = cfg!(all(
            feature = "v4-mkl", target_os = "linux",
            target_arch = "x86_64", target_env = "gnu"
        ));
        for command in ["transcribe-batch", "watch"] {
            for (family, head) in [
                ("gigaam_v4", "rnnt"),
                ("gigaam_v4", "ctc"),
                ("gigaam_multilingual_v2", "rnnt"),
            ] {
                for style in ["raw", "e2e"] {
                    for extra in [vec!["--model-dir", "pack"], vec!["--model-dir", "pack", "--pool-size", "1"]] {
                        let result = validate_profile(command, (family, head, style), &extra);
                        if supported {
                            assert!(result.is_ok(), "{command} {family} {head} {style}: {result:?}");
                        } else {
                            let error = result.unwrap_err();
                            assert!(error.to_string().contains("GNU Linux"), "{command} {family} {head} {style}: {error}");
                        }
                    }
                }
                for (extra, message) in [
                    (vec![], "explicit --model-dir"),
                    (vec!["--model-dir", "pack", "--pool-size", "2"], "one request slot"),
                    (vec!["--model-dir", "pack", "--encoder-intra-threads", "2"], "one CPU thread"),
                    (vec!["--model-dir", "pack", "--vad"], "hotwords or VAD"),
                    (vec!["--model-dir", "pack", "--punctuation", "on"], "punctuation restoration"),
                    (vec!["--model-dir", "pack", "--model-variant", "rnnt"], "model-variant"),
                ] {
                    let error = validate_profile(command, (family, head, "raw"), &extra).unwrap_err();
                    assert!(error.to_string().contains(message), "{command} {family} {head} {extra:?}: {error}");
                }
            }
            let error = validate_profile(command, ("gigaam_multilingual_v2", "ctc", "raw"), &["--model-dir", "pack"]).unwrap_err();
            assert!(error.to_string().contains("Multilingual-v2 requires rnnt"), "{command}: {error}");
            let error = validate_profile(command, ("gigaam_v4", "rnnt", "raw"), &["--model-dir", "pack", "--language-hint", "ru"]).unwrap_err();
            assert!(error.to_string().contains("--language-hint requires --model-family gigaam_multilingual_v2"), "{command}: {error}");
        }
    }
);

crate::test_env::isolated_env_test!(test_multilingual_directory_typed_hint,
    [("GIGASTT_V4_GIGAAM_VAD_MODEL", None), ("GIGASTT_ENCODER_INTRA_THREADS", None), ("GIGASTT_LANGUAGE_HINT", None)] => {
        use clap::{CommandFactory, FromArgMatches};
        let supported = cfg!(all(
            feature = "v4-mkl", target_os = "linux",
            target_arch = "x86_64", target_env = "gnu"
        ));
        for command in ["transcribe-batch", "watch"] {
            let argv = [
                "gigastt", command, "input", "output",
                "--model-family", "gigaam_multilingual_v2",
                "--model-head", "rnnt",
                "--model-precision", "fp32",
                "--transcript-style", "raw",
                "--v4-mkl-runtime-dir", "mkl",
                "--model-dir", "pack",
            ];
            for (hint, canonical) in [
                (None, "auto"),
                (Some("auto"), "auto"),
                (Some("RU-RU-en"), "ru-en"),
                (Some("KZ"), "kk"),
                (Some("kk-kz-en"), "kk-kz-en"),
            ] {
                let mut args = argv.to_vec();
                if let Some(hint) = hint {
                    args.extend_from_slice(&["--language-hint", hint]);
                }
                let matches = crate::Cli::command().try_get_matches_from(args).unwrap();
                let cli = crate::Cli::from_arg_matches(&matches).unwrap();
                let selection = cli.family.resolve().unwrap().unwrap();
                assert_eq!(selection.multilingual_hint, Some(canonical.parse().unwrap()));
                let result = crate::v4_cli::validate_requested_profile(&matches, Some(&selection));
                if supported {
                    assert!(result.is_ok(), "{command} {hint:?}: {result:?}");
                } else {
                    let error = result.unwrap_err();
                    assert!(error.to_string().contains("GNU Linux"), "{command} {hint:?}: {error}");
                }
            }
            for hint in ["", "ru-", "xx", "ru,kk", "ru=0.5"] {
                let mut args = argv.to_vec();
                args.extend_from_slice(&["--language-hint", hint]);
                assert!(crate::Cli::command().try_get_matches_from(args).is_err(), "{command} {hint:?}");
            }
        }
    }
);
