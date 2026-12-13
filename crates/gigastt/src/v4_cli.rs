//! Explicit family selection, isolated from the legacy model variant recipe.
use anyhow::{Result, ensure};
use clap::{ArgMatches, Args, parser::ValueSource};
use gigastt_core::{
    inference::v4::{GIGAAM_VAD_MAX_INPUT_SECONDS, LanguageHint},
    model::{PackHead, TranscriptStyle},
};
use std::path::PathBuf;

#[derive(Args, Default)]
pub(crate) struct FamilyArgs {
    /// Explicit family: gigaam_v3 (default), gigaam_v4, or gigaam_multilingual_v2.
    #[arg(long, global=true, env="GIGASTT_MODEL_FAMILY", value_parser=["gigaam_v3","gigaam_v4","gigaam_multilingual_v2"])]
    model_family: Option<String>,
    /// Explicit recognition head (RNNT or v4 CTC; Multilingual-v2 is RNNT only).
    #[arg(long, global=true, env="GIGASTT_MODEL_HEAD", value_parser=["rnnt","ctc"])]
    model_head: Option<String>,
    /// Explicit v4 transcript style (raw or e2e).
    #[arg(long, global=true, env="GIGASTT_TRANSCRIPT_STYLE", value_parser=["raw","e2e"])]
    transcript_style: Option<String>,
    /// Explicit v4 model precision (fp32 only).
    #[arg(long, global=true, env="GIGASTT_MODEL_PRECISION", value_parser=["fp32"])]
    model_precision: Option<String>,
    /// Multilingual-v2 conditioning hint: auto or hyphen-separated language tags.
    #[arg(
        long,
        global = true,
        env = "GIGASTT_LANGUAGE_HINT",
        value_name = "TAGS"
    )]
    language_hint: Option<LanguageHint>,
    /// Operator-supplied verified v4 MKL runtime directory.
    #[arg(
        long,
        global = true,
        env = "GIGASTT_V4_MKL_RUNTIME_DIR",
        value_name = "PATH"
    )]
    v4_mkl_runtime_dir: Option<PathBuf>,
}

pub(crate) struct V4Selection {
    pub head: PackHead,
    pub style: TranscriptStyle,
    pub mkl_dir: PathBuf,
    pub multilingual_hint: Option<LanguageHint>,
}

impl V4Selection {
    fn supports_gigaam_vad(&self) -> bool {
        self.style == TranscriptStyle::Raw
            && self.head == PackHead::Rnnt
            && self.multilingual_hint.is_none()
    }
}

impl FamilyArgs {
    pub(crate) fn resolve(&self) -> Result<Option<V4Selection>> {
        let multilingual = self.model_family.as_deref() == Some("gigaam_multilingual_v2");
        ensure!(
            multilingual || self.language_hint.is_none(),
            "--language-hint requires --model-family gigaam_multilingual_v2"
        );
        if !multilingual && self.model_family.as_deref() != Some("gigaam_v4") {
            ensure!(
                self.model_head.is_none()
                    && self.transcript_style.is_none()
                    && self.model_precision.is_none()
                    && self.v4_mkl_runtime_dir.is_none(),
                "v4 model head/style/precision/runtime options require --model-family gigaam_v4"
            );
            return Ok(None);
        }
        ensure!(
            self.model_precision.as_deref() == Some("fp32"),
            "v4 requires explicit --model-precision fp32"
        );
        let head = match self.model_head.as_deref() {
            Some("rnnt") => PackHead::Rnnt,
            Some("ctc") if !multilingual => PackHead::Ctc,
            _ => anyhow::bail!(
                "v4 requires explicit --model-head rnnt or ctc; Multilingual-v2 requires rnnt"
            ),
        };
        let style = match self.transcript_style.as_deref() {
            Some("raw") => TranscriptStyle::Raw,
            Some("e2e") => TranscriptStyle::E2e,
            _ => anyhow::bail!("v4 requires explicit --transcript-style raw or e2e"),
        };
        let mkl_dir = self
            .v4_mkl_runtime_dir
            .clone()
            .ok_or_else(|| anyhow::anyhow!("v4 requires --v4-mkl-runtime-dir PATH"))?;
        Ok(Some(V4Selection {
            head,
            style,
            mkl_dir,
            multilingual_hint: multilingual.then(|| self.language_hint.unwrap_or_default()),
        }))
    }
}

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
        ensure!(
            !explicit(args, "pool_size") || args.get_one::<usize>("pool_size") == Some(&1),
            "v4 requires one request slot"
        );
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
    ensure!(
        args.get_one::<usize>("encoder_intra_threads")
            .is_none_or(|&n| n == 1)
            && (directory || args.get_one::<usize>("file_window_concurrency") == Some(&1)),
        "v4 requires one CPU thread and one file request slot"
    );
    if command == "serve" {
        use gigastt_core::ExecutionProviderChoice;
        ensure!(
            !explicit(args, "execution_provider")
                || args.get_one::<ExecutionProviderChoice>("execution_provider")
                    == Some(&ExecutionProviderChoice::Cpu),
            "v4 requires explicit CPU execution (or omit provider)"
        );
        ensure!(
            !explicit(args, "pool_size") || args.get_one::<usize>("pool_size") == Some(&1),
            "v4 requires one request slot"
        );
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
        // The edge profile implies legacy VAD/pool changes.
        ensure!(
            !explicit(args, "profile")
                || args.get_one::<super::serve::ServeProfile>("profile")
                    == Some(&super::serve::ServeProfile::Default),
            "v4 does not support the legacy edge profile"
        );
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

#[allow(clippy::too_many_arguments)]
pub(crate) async fn transcribe(
    selection: V4Selection,
    file: String,
    model_dir: String,
    gigaam_vad_model: Option<PathBuf>,
    format: String,
    output: Option<String>,
    max_chars_per_line: Option<usize>,
    max_words_per_line: Option<usize>,
    word_timestamps: bool,
) -> Result<()> {
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    {
        use gigastt_core::{
            export::{ExportFormat, RenderOpts},
            inference::v4::{GigaamVad, MultilingualV2Engine, V4CtcEngine, V4Engine},
        };
        use std::path::Path;
        use std::str::FromStr;
        let format = ExportFormat::from_str(&format).map_err(|e| anyhow::anyhow!("{e}"))?;
        let result = tokio::task::spawn_blocking(move || -> Result<_> {
            let pack = Path::new(&model_dir);
            let file = Path::new(&file);
            if let Some(vad_path) = gigaam_vad_model.as_deref() {
                ensure!(
                    selection.supports_gigaam_vad(),
                    "GigaAM VAD requires explicit raw v4 RNNT"
                );
                let vad = GigaamVad::load(vad_path, &selection.mkl_dir)?;
                let engine = V4Engine::load(pack, &selection.mkl_dir)?;
                Ok(engine
                    .transcribe_file_with_gigaam_vad(file, selection.style, &vad, None)?
                    .transcript)
            } else if let Some(hint) = selection.multilingual_hint {
                let engine = MultilingualV2Engine::load(pack, &selection.mkl_dir)?;
                Ok(gigastt::server::v4_result(engine.transcribe_file(
                    file,
                    selection.style,
                    hint,
                    None,
                )?))
            } else {
                match selection.head {
                    PackHead::Rnnt => Ok(gigastt::server::v4_result(
                        V4Engine::load(pack, &selection.mkl_dir)?.transcribe_file(
                            file,
                            selection.style,
                            None,
                        )?,
                    )),
                    PackHead::Ctc => Ok(gigastt::server::v4_ctc_result(
                        V4CtcEngine::load(pack, &selection.mkl_dir)?.transcribe_file(
                            file,
                            selection.style,
                            None,
                        )?,
                    )),
                    _ => anyhow::bail!("unsupported v4 head"),
                }
            }
        })
        .await??;
        let rendered = format.render(
            &result,
            &RenderOpts {
                max_chars_per_line: max_chars_per_line.unwrap_or(80),
                max_words_per_line: max_words_per_line.unwrap_or(14),
                include_word_timestamps: word_timestamps,
            },
        );
        if let Some(path) = output {
            std::fs::write(path, rendered)?;
        } else {
            println!("{rendered}");
        }
        Ok(())
    }
    #[cfg(not(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )))]
    {
        let _ = (
            selection.head,
            selection.style,
            selection.mkl_dir,
            selection.multilingual_hint,
            file,
            model_dir,
            gigaam_vad_model,
            format,
            output,
            max_chars_per_line,
            max_words_per_line,
            word_timestamps,
        );
        anyhow::bail!("v4 requires a GNU Linux x86-64 build with --features v4-mkl")
    }
}

/// Load one qualified full-context engine for serial offline directory transcription.
pub(crate) async fn batch_transcribe_fn(
    selection: V4Selection,
    model_dir: String,
    gigaam_vad_model: Option<PathBuf>,
) -> Result<gigastt::batch::TranscribeFn> {
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    {
        use gigastt_core::inference::v4::{GigaamVad, MultilingualV2Engine, V4CtcEngine, V4Engine};
        use std::{path::Path, sync::Arc};

        let style = selection.style;
        tokio::task::spawn_blocking(move || -> Result<gigastt::batch::TranscribeFn> {
            let pack = Path::new(&model_dir);
            if let Some(vad_path) = gigaam_vad_model.as_deref() {
                ensure!(
                    selection.supports_gigaam_vad(),
                    "GigaAM VAD requires explicit raw v4 RNNT"
                );
                let vad = GigaamVad::load(vad_path, &selection.mkl_dir)?;
                let engine = V4Engine::load(pack, &selection.mkl_dir)?;
                return Ok(Arc::new(move |path| {
                    Ok(engine
                        .transcribe_file_with_gigaam_vad(&path, style, &vad, None)?
                        .transcript)
                }));
            }
            if let Some(hint) = selection.multilingual_hint {
                let engine = MultilingualV2Engine::load(pack, &selection.mkl_dir)?;
                return Ok(Arc::new(move |path| {
                    Ok(gigastt::server::v4_result(
                        engine.transcribe_file(&path, style, hint, None)?,
                    ))
                }));
            }
            match selection.head {
                PackHead::Rnnt => {
                    let engine = V4Engine::load(pack, &selection.mkl_dir)?;
                    Ok(Arc::new(move |path| {
                        Ok(gigastt::server::v4_result(
                            engine.transcribe_file(&path, style, None)?,
                        ))
                    }))
                }
                PackHead::Ctc => {
                    let engine = V4CtcEngine::load(pack, &selection.mkl_dir)?;
                    Ok(Arc::new(move |path| {
                        Ok(gigastt::server::v4_ctc_result(
                            engine.transcribe_file(&path, style, None)?,
                        ))
                    }))
                }
                _ => anyhow::bail!("unsupported v4 batch head"),
            }
        })
        .await?
    }
    #[cfg(not(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )))]
    {
        let _ = (selection, model_dir, gigaam_vad_model);
        anyhow::bail!("v4 requires a GNU Linux x86-64 build with --features v4-mkl")
    }
}

pub(crate) async fn serve(
    selection: V4Selection,
    model_dir: String,
    file_vad_model: Option<PathBuf>,
    streaming_dir: Option<PathBuf>,
    future_context_ms: u16,
    config: gigastt::server::ServerConfig,
) -> Result<()> {
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    {
        use gigastt_core::inference::v4::{GigaamVad, MultilingualV2Engine, V4CtcEngine, V4Engine};
        use std::path::Path;
        let style = selection.style;
        ensure!(
            file_vad_model.is_none() || selection.supports_gigaam_vad(),
            "--v4-file-vad-model requires explicit raw GigaAM v4 RNNT FP32"
        );
        if let Some(hint) = selection.multilingual_hint {
            let (engine, streaming) = tokio::task::spawn_blocking(move || -> Result<_> {
                let context = gigastt_core::model::V4StreamContext::from_millis(future_context_ms)?;
                // Validate both separately typed packs before constructing either model.
                if let Some(dir) = streaming_dir.as_deref() {
                    let pack = gigastt_core::model::QualifiedMultilingualStreamingPack::load(dir)?;
                    let file_pack = gigastt_core::model::QualifiedMultilingualV2Pack::load(
                        Path::new(&model_dir),
                    )?;
                    let streaming = gigastt::server::NativeV4Streaming::from_multilingual_pack(
                        &pack,
                        &selection.mkl_dir,
                        context,
                        hint,
                    )?;
                    let engine = MultilingualV2Engine::from_pack(&file_pack, &selection.mkl_dir)?;
                    Ok((engine, Some(streaming)))
                } else {
                    Ok((
                        MultilingualV2Engine::load(Path::new(&model_dir), &selection.mkl_dir)?,
                        None,
                    ))
                }
            })
            .await??;
            gigastt::server::run_multilingual_v2_files_with_streaming(
                engine, style, hint, config, streaming, None,
            )
            .await
        } else if selection.head == PackHead::Ctc {
            let (engine, streaming) = tokio::task::spawn_blocking(move || -> Result<_> {
                let context = gigastt_core::model::V4StreamContext::from_millis(future_context_ms)?;
                let engine = V4CtcEngine::load(Path::new(&model_dir), &selection.mkl_dir)?;
                let streaming = streaming_dir
                    .as_deref()
                    .map(|dir| {
                        gigastt::server::NativeV4Streaming::load_ctc(
                            dir,
                            &selection.mkl_dir,
                            context,
                        )
                    })
                    .transpose()?;
                Ok((engine, streaming))
            })
            .await??;
            gigastt::server::run_v4_ctc_files_with_streaming(engine, style, config, streaming, None)
                .await
        } else {
            ensure!(selection.head == PackHead::Rnnt, "unsupported v4 head");
            let (engine, streaming, vad) = tokio::task::spawn_blocking(move || -> Result<_> {
                let context = gigastt_core::model::V4StreamContext::from_millis(future_context_ms)?;
                let vad = file_vad_model
                    .as_deref()
                    .map(|path| GigaamVad::load(path, &selection.mkl_dir))
                    .transpose()?;
                let engine = V4Engine::load(Path::new(&model_dir), &selection.mkl_dir)?;
                let streaming = streaming_dir
                    .as_deref()
                    .map(|dir| {
                        gigastt::server::NativeV4Streaming::load(dir, &selection.mkl_dir, context)
                    })
                    .transpose()?;
                Ok((engine, streaming, vad))
            })
            .await??;
            if let Some(vad) = vad {
                gigastt::server::run_v4_files_with_gigaam_vad(engine, vad, config, streaming, None)
                    .await
            } else {
                gigastt::server::run_v4_files_with_streaming(engine, style, config, streaming, None)
                    .await
            }
        }
    }
    #[cfg(not(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )))]
    {
        let _ = (
            selection.head,
            selection.style,
            selection.mkl_dir,
            selection.multilingual_hint,
            model_dir,
            file_vad_model,
            streaming_dir,
            future_context_ms,
            config,
        );
        anyhow::bail!("v4 requires a GNU Linux x86-64 build with --features v4-mkl")
    }
}
#[cfg(test)]
mod tests {
    use super::PackHead;
    use clap::Parser;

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
                super::validate_requested_profile(&matches, selection.as_ref())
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
                        if cfg!(all(feature = "v4-mkl", target_os = "linux", target_arch = "x86_64", target_env = "gnu")) {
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

    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    #[tokio::test]
    async fn test_v4_server_file_vad_missing_sidecar_fails_startup() {
        use gigastt_core::{error::GigasttError, model::TranscriptStyle};

        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing-vad.onnx");
        let error = super::serve(
            super::V4Selection {
                head: PackHead::Rnnt,
                style: TranscriptStyle::Raw,
                mkl_dir: dir.path().to_owned(),
                multilingual_hint: None,
            },
            dir.path().join("file-pack").display().to_string(),
            Some(missing.clone()),
            None,
            320,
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
                super::validate_requested_profile(&m, found.as_ref())
            }

            let supported_build = cfg!(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ));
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
                    super::validate_requested_profile(&matches, None)
                        .unwrap_err()
                        .to_string()
                        .contains("GigaAM VAD requires explicit")
                );
            }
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
        let cli = crate::Cli::try_parse_from([
            "gigastt",
            "transcribe",
            "audio.wav",
            "--model-family",
            "gigaam_multilingual_v2",
            "--model-head",
            "ctc",
            "--model-precision",
            "fp32",
            "--transcript-style",
            "raw",
            "--v4-mkl-runtime-dir",
            "/tmp/mkl",
            "--language-hint",
            "ru-en",
        ])
        .unwrap();
        assert!(cli.family.resolve().is_err());
    }

    crate::test_env::isolated_env_test!(test_multilingual_file_profile_admits_explicit_streaming_selection_but_not_v4_pack,
        [("GIGASTT_ENCODER_INTRA_THREADS", None)] => {
            use clap::CommandFactory;
            let args = crate::Cli::command()
                .try_get_matches_from([
                    "gigastt",
                    "serve",
                    "--model-family",
                    "gigaam_multilingual_v2",
                    "--model-dir",
                    "multilingual",
                    "--model-head",
                    "rnnt",
                    "--model-precision",
                    "fp32",
                    "--transcript-style",
                    "raw",
                    "--v4-mkl-runtime-dir",
                    "mkl",
                    "--v4-streaming-model-dir",
                    "v4",
                ])
                .unwrap();
            let selection = super::validate_command(&args);
            if cfg!(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            )) {
                assert!(selection.is_ok());
            } else {
                assert!(
                    selection
                        .unwrap_err()
                        .to_string()
                        .contains("requires a GNU Linux x86-64 build with --features v4-mkl")
                );
            }
            let full = include_str!("../../../models/templates/gigaam-multilingual-v2.toml");
            assert!(gigastt_core::model::MultilingualStreamingPackDescriptor::parse(full).is_err());
            let streaming =
                include_str!("../../../models/templates/gigaam-multilingual-v2-streaming.toml");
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
    crate::test_env::isolated_env_test!(test_v4_directory_profiles,
        [("GIGASTT_V4_GIGAAM_VAD_MODEL", None), ("GIGASTT_ENCODER_INTRA_THREADS", None), ("GIGASTT_LANGUAGE_HINT", None)] => {
            use clap::{CommandFactory, FromArgMatches};
            fn validate_profile(command: &str, family: &str, head: &str, style: &str, extras: &[&str]) -> anyhow::Result<()> {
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
                super::validate_requested_profile(&matches, selection.as_ref())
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
                            let result = validate_profile(command, family, head, style, &extra);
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
                        let error = validate_profile(command, family, head, "raw", &extra).unwrap_err();
                        assert!(error.to_string().contains(message), "{command} {family} {head} {extra:?}: {error}");
                    }
                }
                let error = validate_profile(command, "gigaam_multilingual_v2", "ctc", "raw", &["--model-dir", "pack"]).unwrap_err();
                assert!(error.to_string().contains("Multilingual-v2 requires rnnt"), "{command}: {error}");
                let error = validate_profile(command, "gigaam_v4", "rnnt", "raw", &["--model-dir", "pack", "--language-hint", "ru"]).unwrap_err();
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
                    let result = super::validate_requested_profile(&matches, Some(&selection));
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

    crate::test_env::isolated_env_test!(test_v4_metrics_cli_configuration,
        [
            ("GIGASTT_METRICS", None),
            ("GIGASTT_METRICS_LISTEN", None),
        ] => {
            use clap::CommandFactory;
            let supported = cfg!(all(feature = "v4-mkl", target_os = "linux", target_arch = "x86_64", target_env = "gnu"));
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
        assert_eq!(
            result.is_ok(),
            cfg!(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))
        );
    }
}
