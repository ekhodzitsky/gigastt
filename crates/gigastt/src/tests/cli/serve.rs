use super::*;

#[test]
fn test_cli_serve_parsing() {
    let cli = Cli::parse_from(["gigastt", "serve", "--port", "1234", "--bind-all"]);
    match cli.command {
        Commands::Serve(ServeArgs {
            port,
            bind_all,
            metrics,
            model_variant,
            ..
        }) => {
            assert_eq!(port, 1234);
            assert!(bind_all);
            assert!(!metrics);
            // No --model-variant → None (auto-detect from disk).
            assert_eq!(model_variant, None);
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_profile_edge_defaults_pool_and_vad_flags() {
    // Parsing only: profile field is Edge; runtime applies pool/vad in main.
    let cli = Cli::try_parse_from(["gigastt", "serve", "--profile", "edge"]).expect("parse");
    match cli.command {
        Commands::Serve(ServeArgs {
            profile,
            pool_size,
            vad,
            ..
        }) => {
            assert_eq!(profile, ServeProfile::Edge);
            // clap defaults before profile application:
            assert_eq!(pool_size, 2);
            assert!(!vad);
        }
        _ => panic!("expected Serve"),
    }
}

isolated_env_test!(test_cli_serve_optimized_cache_dir_flag_and_env,
    [("GIGASTT_OPTIMIZED_CACHE_DIR", None)] => {
        // Unset → None: the engine keeps `<model-dir>/optimized_cache`.
        let cli = Cli::parse_from(["gigastt", "serve"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                optimized_cache_dir,
                ..
            }) => assert_eq!(optimized_cache_dir, None),
            _ => panic!("expected Serve"),
        }
        // Explicit flag wins.
        let cli = Cli::parse_from([
            "gigastt",
            "serve",
            "--optimized-cache-dir",
            "/var/cache/gigastt",
        ]);
        match cli.command {
            Commands::Serve(ServeArgs {
                optimized_cache_dir,
                ..
            }) => assert_eq!(optimized_cache_dir.as_deref(), Some("/var/cache/gigastt")),
            _ => panic!("expected Serve"),
        }
    },
    [("GIGASTT_OPTIMIZED_CACHE_DIR", Some("/tmp/gigastt-cache"))] => {
        // Env var fallback.
        let cli = Cli::parse_from(["gigastt", "serve"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                optimized_cache_dir,
                ..
            }) => assert_eq!(optimized_cache_dir.as_deref(), Some("/tmp/gigastt-cache")),
            _ => panic!("expected Serve"),
        }
    },
);

isolated_env_test!(test_cli_serve_encoder_intra_threads_default,
    [("GIGASTT_ENCODER_INTRA_THREADS", None)] => {
        // Unset → None, so the default resolves from the pool size at load time.
        let cli = Cli::parse_from(["gigastt", "serve"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                encoder_intra_threads,
                ..
            }) => assert_eq!(encoder_intra_threads, None),
            _ => panic!("expected Serve"),
        }
    },
);

isolated_env_test!(test_cli_serve_encoder_intra_threads_flag,
    [("GIGASTT_ENCODER_INTRA_THREADS", None)] => {
        let cli = Cli::parse_from(["gigastt", "serve", "--encoder-intra-threads", "4"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                encoder_intra_threads,
                ..
            }) => assert_eq!(encoder_intra_threads, Some(4)),
            _ => panic!("expected Serve"),
        }
    },
);

isolated_env_test!(test_cli_serve_encoder_intra_threads_env,
    [("GIGASTT_ENCODER_INTRA_THREADS", Some("6"))] => {
        let cli = Cli::parse_from(["gigastt", "serve"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                encoder_intra_threads,
                ..
            }) => assert_eq!(encoder_intra_threads, Some(6)),
            _ => panic!("expected Serve"),
        }
    },
);

isolated_env_test!(test_cli_serve_file_window_concurrency_default,
    [("GIGASTT_FILE_WINDOW_CONCURRENCY", None)] => {
        let cli = Cli::parse_from(["gigastt", "serve"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                file_window_concurrency,
                ..
            }) => assert_eq!(file_window_concurrency, 1),
            _ => panic!("expected Serve"),
        }
    },
);

isolated_env_test!(test_cli_serve_file_window_concurrency_flag,
    [("GIGASTT_FILE_WINDOW_CONCURRENCY", None)] => {
        let cli = Cli::parse_from(["gigastt", "serve", "--file-window-concurrency", "2"]);
        match cli.command {
            Commands::Serve(ServeArgs {
                file_window_concurrency,
                ..
            }) => assert_eq!(file_window_concurrency, 2),
            _ => panic!("expected Serve"),
        }
    },
);

#[test]
fn test_cli_serve_execution_provider_default_exact_and_env() {
    let cli = Cli::parse_from(["gigastt", "serve"]);
    match cli.command {
        Commands::Serve(ServeArgs {
            execution_provider, ..
        }) => assert_eq!(
            execution_provider,
            gigastt_core::ExecutionProviderChoice::Auto
        ),
        _ => panic!("expected serve"),
    }
    let cli = Cli::parse_from(["gigastt", "serve", "--execution-provider", "cpu"]);
    match cli.command {
        Commands::Serve(ServeArgs {
            execution_provider, ..
        }) => assert_eq!(
            execution_provider,
            gigastt_core::ExecutionProviderChoice::Cpu
        ),
        _ => panic!("expected serve"),
    }
    let cli = Cli::try_parse_from(["gigastt", "serve", "--execution-provider", "vulkan"]);
    assert!(cli.is_err());
}

#[test]
fn test_cli_serve_model_variant_override() {
    let cli = Cli::parse_from(["gigastt", "serve", "--model-variant", "e2e_rnnt"]);
    match cli.command {
        Commands::Serve(ServeArgs { model_variant, .. }) => {
            assert_eq!(model_variant, Some(ModelVariant::E2eRnnt));
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_model_variant_explicit_rnnt() {
    let cli = Cli::parse_from(["gigastt", "serve", "--model-variant", "rnnt"]);
    match cli.command {
        Commands::Serve(ServeArgs { model_variant, .. }) => {
            assert_eq!(model_variant, Some(ModelVariant::Rnnt));
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_rejects_unknown_model_variant() {
    let res = Cli::try_parse_from(["gigastt", "serve", "--model-variant", "whisper"]);
    assert!(res.is_err(), "unknown variant must be rejected by clap");
}

#[test]
fn test_cli_serve_punctuation_defaults_auto() {
    let cli = Cli::parse_from(["gigastt", "serve"]);
    match cli.command {
        Commands::Serve(ServeArgs {
            punctuation,
            punct_model_dir,
            ..
        }) => {
            assert_eq!(punctuation, PunctuationMode::Auto);
            assert!(punct_model_dir.contains("punct"));
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_punctuation_override() {
    let cli = Cli::parse_from([
        "gigastt",
        "serve",
        "--punctuation",
        "on",
        "--punct-model-dir",
        "/tmp/punct",
    ]);
    match cli.command {
        Commands::Serve(ServeArgs {
            punctuation,
            punct_model_dir,
            ..
        }) => {
            assert_eq!(punctuation, PunctuationMode::On);
            assert_eq!(punct_model_dir, "/tmp/punct");
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_itn_defaults_auto() {
    let cli = Cli::parse_from(["gigastt", "serve"]);
    match cli.command {
        Commands::Serve(ServeArgs { itn, .. }) => assert_eq!(itn, ItnMode::Auto),
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_hotwords_flags() {
    let cli = Cli::parse_from([
        "gigastt",
        "serve",
        "--hotwords-file",
        "/tmp/hw.txt",
        "--hotwords-default",
        "--hotwords-boost",
        "8.5",
    ]);
    match cli.command {
        Commands::Serve(ServeArgs {
            hotwords_file,
            hotwords_default,
            hotwords_boost,
            ..
        }) => {
            assert_eq!(hotwords_file, Some("/tmp/hw.txt".to_string()));
            assert!(hotwords_default);
            assert_eq!(hotwords_boost, Some(8.5));
        }
        _ => panic!("expected Serve"),
    }
}

#[test]
fn test_cli_serve_hotwords_default_off() {
    let cli = Cli::parse_from(["gigastt", "serve"]);
    match cli.command {
        Commands::Serve(ServeArgs {
            hotwords_file,
            hotwords_default,
            hotwords_boost,
            ..
        }) => {
            assert_eq!(hotwords_file, None);
            assert!(!hotwords_default);
            assert_eq!(hotwords_boost, None);
        }
        _ => panic!("expected Serve"),
    }
}
