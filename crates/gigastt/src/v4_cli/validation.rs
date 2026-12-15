//! Validate explicit profiles before loading engines or touching the filesystem.
use super::V4Selection;
use anyhow::{Result, ensure};
use clap::{ArgMatches, parser::ValueSource};
use gigastt_core::inference::v4::GIGAAM_VAD_MAX_INPUT_SECONDS;
use std::path::PathBuf;

fn explicit(args: &ArgMatches, id: &str) -> bool {
    matches!(
        args.value_source(id),
        Some(ValueSource::CommandLine | ValueSource::EnvVariable)
    )
}

pub(crate) fn validate_requested_profile(
    matches: &ArgMatches,
    selection: Option<&V4Selection>,
) -> Result<()> {
    if let Some((command, args)) = matches.subcommand()
        && matches!(command, "transcribe" | "transcribe-batch" | "watch")
        && args.get_one::<PathBuf>("v4_gigaam_vad_model").is_some()
    {
        ensure!(
            selection.is_some_and(V4Selection::supports_gigaam_vad),
            "GigaAM VAD requires explicit --model-family gigaam_v4, --model-head rnnt, \
             --model-precision fp32 and --transcript-style raw"
        );
        ensure!(
            command == "transcribe" || !args.get_flag("delete_source"),
            "GigaAM VAD requires keeping or archiving the input file. Omit --delete-source."
        );
    }
    if matches
        .subcommand_matches("serve")
        .is_some_and(|args| explicit(args, "v4_file_vad_model"))
    {
        ensure!(
            selection.is_some_and(V4Selection::supports_gigaam_vad),
            "--v4-file-vad-model requires explicit raw GigaAM v4 RNNT FP32"
        );
    }
    if selection.is_some() {
        validate_command(matches)?;
    }
    Ok(())
}

pub(crate) fn validate_command(matches: &ArgMatches) -> Result<()> {
    let (command, args) = matches
        .subcommand()
        .ok_or_else(|| anyhow::anyhow!("missing subcommand"))?;
    ensure!(
        matches!(
            command,
            "serve" | "transcribe" | "transcribe-batch" | "watch"
        ),
        "v4 supports serve, transcribe, offline transcribe-batch and offline watch"
    );
    let directory = matches!(command, "transcribe-batch" | "watch");
    if directory {
        validate_directory(args)?;
    }
    if args
        .get_one::<String>("model_family")
        .is_some_and(|family| family == "gigaam_multilingual_v2")
    {
        ensure!(
            explicit(args, "model_dir"),
            "Multilingual-v2 requires an explicit --model-dir PATH"
        );
    }
    validate_legacy_options(args)?;
    validate_runtime(command, args, directory)
}

fn validate_runtime(command: &str, args: &ArgMatches, directory: bool) -> Result<()> {
    ensure!(
        args.get_one::<usize>("encoder_intra_threads")
            .is_none_or(|&n| n == 1)
            && (directory || args.get_one::<usize>("file_window_concurrency") == Some(&1)),
        "v4 requires one CPU thread and one file request slot"
    );
    if command == "serve" {
        validate_server(args)?;
    } else if !directory {
        ensure!(
            !args.get_flag("stereo_speakers")
                && !explicit(args, "codec")
                && !explicit(args, "sample_rate"),
            "v4 does not support speaker splitting or raw headerless telephony"
        );
    }
    ensure!(
        cfg!(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )),
        "v4 requires a GNU Linux x86-64 build with --features v4-mkl"
    );
    Ok(())
}

fn validate_directory(args: &ArgMatches) -> Result<()> {
    let family = args.get_one::<String>("model_family").map(String::as_str);
    let head = args.get_one::<String>("model_head").map(String::as_str);
    ensure!(
        matches!(
            (family, head),
            (Some("gigaam_v4"), Some("rnnt" | "ctc"))
                | (Some("gigaam_multilingual_v2"), Some("rnnt"))
        ),
        "v4 directory transcription supports explicit GigaAM v4 RNNT/CTC or Multilingual-v2 RNNT"
    );
    ensure!(
        explicit(args, "model_dir"),
        "v4 directory transcription requires an explicit --model-dir PATH"
    );
    validate_pool(args)
}

fn validate_pool(args: &ArgMatches) -> Result<()> {
    ensure!(
        !explicit(args, "pool_size") || args.get_one::<usize>("pool_size") == Some(&1),
        "v4 requires one request slot"
    );
    Ok(())
}

fn validate_legacy_options(args: &ArgMatches) -> Result<()> {
    let unsupported = [
        "model_variant",
        "punct_model_dir",
        "vad_model_dir",
        "hotwords_file",
        "hotwords_boost",
        "vad_threshold",
        "vad_min_silence_ms",
    ];
    for id in unsupported {
        ensure!(
            !explicit(args, id),
            "v4 does not support --{}",
            id.replace('_', "-")
        );
    }
    use gigastt::boot::{ItnMode, PunctuationMode};
    ensure!(
        !explicit(args, "punctuation")
            || args.get_one::<PunctuationMode>("punctuation") == Some(&PunctuationMode::Off),
        "v4 does not support punctuation restoration; use --punctuation off or omit it"
    );
    ensure!(
        !explicit(args, "itn") || args.get_one::<ItnMode>("itn") == Some(&ItnMode::Off),
        "v4 does not support extra ITN; use --itn off or omit it"
    );
    ensure!(
        !args.get_flag("hotwords_default") && !args.get_flag("vad"),
        "v4 does not support hotwords or VAD"
    );
    Ok(())
}

fn validate_server(args: &ArgMatches) -> Result<()> {
    use gigastt_core::ExecutionProviderChoice;
    ensure!(
        !explicit(args, "execution_provider")
            || args.get_one::<ExecutionProviderChoice>("execution_provider")
                == Some(&ExecutionProviderChoice::Cpu),
        "v4 requires explicit CPU execution (or omit provider)"
    );
    validate_pool(args)?;
    ensure!(
        args.get_one::<usize>("pool_min_size") == Some(&1)
            && args.get_one::<usize>("batch_pool_size") == Some(&0),
        "v4 requires pool minimum one and no batch pool"
    );
    ensure!(
        args.get_one::<u32>("jobs_retry").is_none_or(|&n| n == 0),
        "v4 job retries are unsupported; omit or set --jobs-retry 0"
    );
    ensure!(
        !args.get_flag("jobs_file_zero_context"),
        "v4 does not support the legacy jobs zero-context option"
    );
    ensure!(
        !args.get_flag("metrics")
            || args
                .get_one::<std::net::SocketAddr>("metrics_listen")
                .is_none_or(|address| address.ip().is_loopback()),
        "v4 metrics listener requires a loopback address"
    );
    validate_file_limits(args)?;
    validate_streaming(args)?;
    // The edge profile implies legacy VAD/pool changes.
    ensure!(
        !explicit(args, "profile")
            || args.get_one::<crate::serve::ServeProfile>("profile")
                == Some(&crate::serve::ServeProfile::Default),
        "v4 does not support the legacy edge profile"
    );
    Ok(())
}

fn validate_file_limits(args: &ArgMatches) -> Result<()> {
    for id in [
        "stream_ctc_model_dir",
        "optimized_cache_dir",
        "endpoint_mode",
        "endpoint_silence_ms",
        "stream_max_window_secs",
        "stream_stable_prefix",
        "config",
    ] {
        ensure!(
            !explicit(args, id),
            "v4 file server does not support --{}",
            id.replace('_', "-")
        );
    }
    let ceiling = if explicit(args, "v4_file_vad_model") {
        GIGAAM_VAD_MAX_INPUT_SECONDS
    } else {
        30
    };
    ensure!(
        args.get_one::<u64>("max_audio_secs")
            .is_none_or(|&n| n <= ceiling),
        "v4 supports at most {ceiling} seconds per file with the selected profile"
    );
    Ok(())
}

fn validate_streaming(args: &ArgMatches) -> Result<()> {
    if explicit(args, "v4_streaming_model_dir") {
        gigastt_core::model::V4StreamContext::from_millis(
            args.get_one::<u16>("v4_streaming_future_context_ms")
                .copied()
                .unwrap_or(320),
        )?;
        ensure!(
            args.get_one::<usize>("ws_frame_max_bytes")
                .is_none_or(|n| *n >= 2),
            "native v4 WebSocket frame limit must admit at least one PCM16 sample"
        );
    } else {
        for id in [
            "idle_timeout_secs",
            "ws_frame_max_bytes",
            "max_session_secs",
        ] {
            ensure!(
                !explicit(args, id),
                "v4 file server does not support --{} without a native streaming pack",
                id.replace('_', "-")
            );
        }
    }
    Ok(())
}
