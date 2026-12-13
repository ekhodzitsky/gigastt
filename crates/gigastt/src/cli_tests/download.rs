use super::*;

#[test]
fn test_cli_download_accepts_explicit_rnnt_pack() {
    Cli::try_parse_from([
        "gigastt",
        "download",
        "--pack",
        "gigaam-v4-rnnt-fp32-cpu-v1",
        "--destination",
        "models-v4",
        "--archive",
        "bundle.tar.gz",
    ])
    .expect("explicit v4 pack and destination");
}

fn validate_pack_flags(extra: &[&str]) -> anyhow::Result<()> {
    validate_pack_options(crate::v4_pack::RNNT_PACK, extra)
}

fn validate_pack_options(pack_id: &str, extra: &[&str]) -> anyhow::Result<()> {
    let base = [
        "gigastt",
        "download",
        "--pack",
        pack_id,
        "--destination",
        "models-v4",
    ];
    let matches =
        Cli::command().try_get_matches_from(base.into_iter().chain(extra.iter().copied()))?;
    let cli = Cli::from_arg_matches(&matches)?;
    match cli.command {
        Commands::Download {
            progress,
            archive,
            pack_index,
            ..
        } => crate::v4_pack::validate_options(
            matches.subcommand_matches("download").unwrap(),
            progress,
            cli.offline,
            pack_id,
            archive.as_deref(),
            pack_index.as_deref(),
        ),
        _ => unreachable!("expected Download"),
    }
}

isolated_env_test!(test_cli_download_v4_pack_validation,
    [("GIGASTT_MODEL_VARIANT", None), ("GIGASTT_MODEL_FAMILY", None),
     ("GIGASTT_DOWNLOAD_PROGRESS", None), ("GIGASTT_OFFLINE", None)] => {
        assert!(validate_pack_flags(&[]).is_ok());
        assert!(validate_pack_flags(&["--offline", "--archive", "pack.tar.gz"]).is_ok());
        assert!(validate_pack_flags(&["--offline"]).unwrap_err().to_string().contains("requires --archive"));
        for conflict in [
            &["--model-dir", "legacy"][..],
            &["--model-variant", "rnnt"],
            &["--model-family", "gigaam_v3"],
            #[cfg(feature = "diarization")]
            &["--skip-diarization"],
            #[cfg(feature = "ane")]
            &["--ane"],
        ] {
            let error = validate_pack_flags(conflict).unwrap_err().to_string();
            assert!(error.contains(conflict[0]), "{error}");
        }
        assert!(validate_pack_flags(&["--progress", "json"]).unwrap_err().to_string().contains("--progress human"));
        for options in [
            &["--pack", "gigaam-v4-rnnt-fp32-cpu-v1"][..],
            &["--destination", "models-v4"],
            &["--archive", "pack.tar.gz"],
            &["--pack", "wrong", "--destination", "models-v4"],
        ] {
            assert!(Cli::try_parse_from(["gigastt", "download"].into_iter().chain(options.iter().copied())).is_err());
        }
    },
    [("GIGASTT_MODEL_VARIANT", Some("rnnt"))] => {
        assert!(validate_pack_flags(&[]).unwrap_err().to_string().contains("--model-variant"));
    },
    [("GIGASTT_MODEL_VARIANT", None), ("GIGASTT_DOWNLOAD_PROGRESS", Some("json"))] => {
        assert!(validate_pack_flags(&[]).unwrap_err().to_string().contains("--progress human"));
    },
    [("GIGASTT_MODEL_VARIANT", None), ("GIGASTT_DOWNLOAD_PROGRESS", None), ("GIGASTT_OFFLINE", Some("1"))] => {
        assert!(validate_pack_flags(&[]).unwrap_err().to_string().contains("requires --archive"));
        assert!(validate_pack_flags(&["--archive", "pack.tar.gz"]).is_ok());
    },
);

isolated_env_test!(test_cli_download_supplemental_pack_routes,
    [("GIGASTT_MODEL_VARIANT", None), ("GIGASTT_MODEL_FAMILY", None),
     ("GIGASTT_DOWNLOAD_PROGRESS", None), ("GIGASTT_OFFLINE", None)] => {
        for id in crate::v4_pack::PACK_IDS {
            if id == crate::v4_pack::RNNT_PACK {
                let error = validate_pack_options(id, &["--pack-index", "index.json"]).unwrap_err();
                assert!(error.to_string().contains("RNNT pack uses --archive"));
                continue;
            }
            assert!(validate_pack_options(id, &[]).is_ok(), "{id}");
            assert!(validate_pack_options(id, &["--offline", "--pack-index", "index.json"]).is_ok(), "{id}");
            for (options, message) in [
                (&["--offline"][..], "requires --pack-index"),
                (&["--archive", "pack.tar.gz"], "Supplemental packs use --pack-index"),
                (&["--archive", "pack.tar.gz", "--pack-index", "index.json"], "cannot be used with"),
                (&["--model-variant", "rnnt"], "does not accept --model-variant"),
            ] {
                let error = validate_pack_options(id, options).unwrap_err();
                assert!(error.to_string().contains(message), "{id}: {error}");
            }
        }
        assert!(Cli::try_parse_from(["gigastt", "download", "--pack-index", "index.json"]).is_err());
    },
    [("GIGASTT_MODEL_VARIANT", None), ("GIGASTT_MODEL_FAMILY", None),
     ("GIGASTT_DOWNLOAD_PROGRESS", None), ("GIGASTT_OFFLINE", Some("1"))] => {
        let id = "gigaam-v4-vad-fp32-cpu-v1";
        assert!(validate_pack_options(id, &[]).unwrap_err().to_string().contains("requires --pack-index"));
        assert!(validate_pack_options(id, &["--pack-index", "index.json"]).is_ok());
    },
);

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
isolated_env_test!(test_cli_download_v4_pack_missing_minisign,
    [("PATH", Some("/nonexistent-gigastt-test-path"))] => {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("pack");
        let error = tokio::runtime::Runtime::new().unwrap().block_on(crate::v4_pack::install(&dest, crate::v4_pack::RNNT_PACK, None, None)).unwrap_err();
        assert!(format!("{error:#}").contains("Install minisign"));
        assert!(!dest.exists());
    },
);

#[test]
fn test_cli_download_parsing() {
    let cli = Cli::parse_from(["gigastt", "download", "--model-dir", "/tmp/models"]);
    match cli.command {
        Commands::Download {
            model_dir,
            model_variant,
            ..
        } => {
            assert_eq!(model_dir, "/tmp/models");
            assert_eq!(model_variant, ModelVariant::Rnnt);
        }
        _ => panic!("expected Download"),
    }
}

#[test]
fn test_cli_download_model_variant_override() {
    let cli = Cli::parse_from(["gigastt", "download", "--model-variant", "e2e_rnnt"]);
    match cli.command {
        Commands::Download { model_variant, .. } => {
            assert_eq!(model_variant, ModelVariant::E2eRnnt);
        }
        _ => panic!("expected Download"),
    }
}

#[test]
fn test_cli_cache_gc_parsing() {
    let cli = Cli::try_parse_from([
        "gigastt",
        "cache-gc",
        "--model-dir",
        "/tmp/models",
        "--dry-run",
        "--dedupe",
        "--optimized-cache-dir",
        "/var/cache/gigastt",
    ])
    .expect("parse cache-gc");
    match cli.command {
        Commands::CacheGc {
            model_dir,
            dry_run,
            dedupe,
            optimized_cache_dir,
        } => {
            assert_eq!(model_dir, "/tmp/models");
            assert!(dry_run);
            assert!(dedupe);
            assert_eq!(optimized_cache_dir.as_deref(), Some("/var/cache/gigastt"));
        }
        _ => panic!("expected CacheGc"),
    }
}

isolated_env_test!(test_cli_cache_gc_optimized_cache_dir_defaults_to_none,
    [("GIGASTT_OPTIMIZED_CACHE_DIR", None)] => {
        let cli = Cli::try_parse_from(["gigastt", "cache-gc"]).expect("parse cache-gc");
        match cli.command {
            Commands::CacheGc {
                optimized_cache_dir,
                ..
            } => {
                assert_eq!(optimized_cache_dir, None);
            }
            _ => panic!("expected CacheGc"),
        }
    },
);

isolated_env_test!(test_cli_cache_gc_optimized_cache_dir_env_var,
    [("GIGASTT_OPTIMIZED_CACHE_DIR", Some("/var/cache/gigastt"))] => {
        let cli = Cli::try_parse_from(["gigastt", "cache-gc"]).expect("parse cache-gc");
        match cli.command {
            Commands::CacheGc {
                optimized_cache_dir,
                ..
            } => {
                assert_eq!(optimized_cache_dir.as_deref(), Some("/var/cache/gigastt"));
            }
            _ => panic!("expected CacheGc"),
        }
    },
);

#[cfg(feature = "quantize")]
#[test]
fn test_cli_quantize_parsing() {
    let cli = Cli::parse_from(["gigastt", "quantize", "--force"]);
    match cli.command {
        Commands::Quantize {
            force, skip_conv, ..
        } => {
            assert!(force);
            assert!(!skip_conv);
        }
        _ => panic!("expected Quantize"),
    }

    let cli = Cli::parse_from(["gigastt", "quantize", "--skip-conv", "--force"]);
    match cli.command {
        Commands::Quantize {
            force, skip_conv, ..
        } => {
            assert!(force);
            assert!(skip_conv);
        }
        _ => panic!("expected Quantize"),
    }
}

#[cfg(feature = "quantize")]
#[test]
fn test_cli_quantize_explicit_head_and_legacy_recipe() {
    let cli = Cli::try_parse_from([
        "gigastt",
        "quantize",
        "--model-variant",
        "e2e_rnnt",
        "--quantize-conv",
    ])
    .unwrap();
    match cli.command {
        Commands::Quantize {
            model_variant,
            quantize_conv,
            ..
        } => {
            assert_eq!(model_variant, Some(ModelVariant::E2eRnnt));
            assert!(quantize_conv);
        }
        _ => panic!("expected Quantize"),
    }
    assert!(
        Cli::try_parse_from(["gigastt", "quantize", "--skip-conv", "--quantize-conv",]).is_err()
    );
}

#[test]
fn test_cli_download_parses() {
    let cli = Cli::try_parse_from(["gigastt", "download"]).expect("parse");
    match cli.command {
        Commands::Download { model_variant, .. } => {
            assert_eq!(model_variant, ModelVariant::Rnnt);
        }
        _ => panic!("expected Download"),
    }
}

#[test]
fn test_cli_download_rejects_fp32_flag() {
    let err = match Cli::try_parse_from(["gigastt", "download", "--fp32"]) {
        Ok(_) => panic!("fp32 flag must be removed from download"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("unexpected") || msg.contains("fp32") || msg.contains("unknown"),
        "expected clap to reject --fp32, got: {msg}"
    );
}

isolated_env_test!(test_cli_download_progress_defaults_to_human,
    [("GIGASTT_DOWNLOAD_PROGRESS", None)] => {
        let cli = Cli::parse_from(["gigastt", "download"]);
        match cli.command {
            Commands::Download { progress, .. } => assert_eq!(progress, ProgressMode::Human),
            _ => panic!("expected Download"),
        }
    },
);

isolated_env_test!(test_cli_download_progress_json_flag,
    [("GIGASTT_DOWNLOAD_PROGRESS", None)] => {
        let cli = Cli::parse_from(["gigastt", "download", "--progress", "json"]);
        match cli.command {
            Commands::Download { progress, .. } => assert_eq!(progress, ProgressMode::Json),
            _ => panic!("expected Download"),
        }
    },
);

isolated_env_test!(test_cli_download_progress_env_var,
    [("GIGASTT_DOWNLOAD_PROGRESS", Some("json"))] => {
        let cli = Cli::parse_from(["gigastt", "download"]);
        match cli.command {
            Commands::Download { progress, .. } => assert_eq!(progress, ProgressMode::Json),
            _ => panic!("expected Download"),
        }
    },
);

#[cfg(feature = "ane")]
#[test]
fn test_cli_download_ane_flag() {
    let cli = Cli::parse_from(["gigastt", "download", "--ane"]);
    match cli.command {
        Commands::Download { ane, .. } => assert!(ane),
        _ => panic!("expected Download"),
    }
    // Absent by default.
    let cli = Cli::parse_from(["gigastt", "download"]);
    match cli.command {
        Commands::Download { ane, .. } => assert!(!ane),
        _ => panic!("expected Download"),
    }
}
