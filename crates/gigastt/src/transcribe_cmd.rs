//! Offline `transcribe` / `transcribe-batch` / `watch` command bodies.

use crate::{TranscribeBatchArgs, WatchArgs, v4_cli::V4Selection};
use clap::Args;
use gigastt::batch;
use gigastt::boot::{
    EngineRecipe, ItnMode, PunctuationMode, parse_itn_mode, parse_punctuation_mode,
};
use gigastt_core::error::GigasttError;
use gigastt_core::export::RenderOpts;
use gigastt_core::inference;
use gigastt_core::model;
use gigastt_core::model::ModelVariant;

mod single;
pub(crate) use single::run_transcribe;
#[cfg(test)]
mod tests;

/// Engine / post-processing flags shared by the offline directory commands
/// (`transcribe-batch`, `watch`). Mirrors the corresponding `transcribe` flags.
#[derive(Args)]
pub(crate) struct OfflineEngineArgs {
    /// Model directory
    #[arg(long, default_value_t = model::default_model_dir())]
    pub(crate) model_dir: String,

    /// Recognition head to use. Omit to auto-detect from the model directory.
    /// Env: GIGASTT_MODEL_VARIANT.
    #[arg(
        long,
        env = "GIGASTT_MODEL_VARIANT",
        value_parser = crate::parse_model_variant
    )]
    pub(crate) model_variant: Option<ModelVariant>,

    /// Punctuation + capitalization restoration: `on`, `off`, or `auto`.
    /// Env: GIGASTT_PUNCTUATION.
    #[arg(
        long,
        env = "GIGASTT_PUNCTUATION",
        default_value = "auto",
        value_parser = parse_punctuation_mode
    )]
    pub(crate) punctuation: PunctuationMode,

    /// Directory holding the optional punctuation model.
    /// Env: GIGASTT_PUNCT_MODEL_DIR.
    #[arg(
        long,
        env = "GIGASTT_PUNCT_MODEL_DIR",
        default_value_t = model::default_punct_model_dir()
    )]
    pub(crate) punct_model_dir: String,

    /// Inverse text normalization (Russian number-words → digits):
    /// `on`, `off`, or `auto`. Env: GIGASTT_ITN.
    #[arg(
        long,
        env = "GIGASTT_ITN",
        default_value = "auto",
        value_parser = parse_itn_mode
    )]
    pub(crate) itn: ItnMode,

    /// Contextual hotword biasing: path to a file of phrases to boost (one
    /// phrase per line, optional `\t<weight>` suffix). Env: GIGASTT_HOTWORDS_FILE.
    #[arg(long, env = "GIGASTT_HOTWORDS_FILE")]
    pub(crate) hotwords_file: Option<String>,

    /// Also bias the built-in Russian brand/acronym lexicon.
    /// Env: GIGASTT_HOTWORDS_DEFAULT.
    #[arg(long, env = "GIGASTT_HOTWORDS_DEFAULT", default_value_t = false)]
    pub(crate) hotwords_default: bool,

    /// Additive logit boost applied to hotword continuation tokens [default: 5.0].
    /// Env: GIGASTT_HOTWORDS_BOOST.
    #[arg(long, env = "GIGASTT_HOTWORDS_BOOST")]
    pub(crate) hotwords_boost: Option<f32>,

    /// Voice activity detection: skip silence before decoding. Env: GIGASTT_VAD.
    #[arg(long, env = "GIGASTT_VAD", default_value_t = false)]
    pub(crate) vad: bool,

    /// Optional local qualified GigaAM VAD ONNX for explicit v4 raw RNNT FP32.
    /// Env: GIGASTT_V4_GIGAAM_VAD_MODEL.
    #[arg(long, env = "GIGASTT_V4_GIGAAM_VAD_MODEL", value_name = "PATH")]
    pub(crate) v4_gigaam_vad_model: Option<std::path::PathBuf>,

    /// VAD speech-probability threshold in [0,1] [default: 0.5].
    /// Env: GIGASTT_VAD_THRESHOLD.
    #[arg(long, env = "GIGASTT_VAD_THRESHOLD")]
    pub(crate) vad_threshold: Option<f32>,

    /// Minimum trailing silence (ms) to close a speech region [default: 500].
    /// Env: GIGASTT_VAD_MIN_SILENCE_MS.
    #[arg(long, env = "GIGASTT_VAD_MIN_SILENCE_MS")]
    pub(crate) vad_min_silence_ms: Option<u32>,

    /// Directory holding the Silero VAD model (`silero_vad.onnx`).
    /// Env: GIGASTT_VAD_MODEL_DIR.
    #[arg(long, env = "GIGASTT_VAD_MODEL_DIR", default_value_t = model::default_vad_model_dir())]
    pub(crate) vad_model_dir: String,

    /// Intra-op thread count for the encoder session on the CPU build. When
    /// unset, defaults to the logical CPU count divided across the pool.
    /// Do not set `1` on multi-core hosts unless debugging — it is ~3× slower
    /// than auto. Explicit `1` is still honoured for debug passthrough.
    /// Env: GIGASTT_ENCODER_INTRA_THREADS.
    #[arg(long, env = "GIGASTT_ENCODER_INTRA_THREADS")]
    pub(crate) encoder_intra_threads: Option<usize>,

    /// Number of concurrent transcription workers (engine session pool).
    /// Encoder weights are memory-mapped and shared; budget resident
    /// footprint (~46 MB at `--pool-size 1`, ~66 MB at the default 2).
    /// `ps` RSS is higher (~277 / ~510 MB). Pool > 1 can cost ~10–20%
    /// single-job RTF (threads split across slots). CLI-only.
    #[arg(long, default_value_t = 2)]
    pub(crate) pool_size: usize,
}

/// Output / source-policy flags shared by `transcribe-batch` and `watch`.
#[derive(Args)]
pub(crate) struct BatchOutputArgs {
    /// Export formats, comma-separated: txt, json, md, srt, vtt.
    /// One `<stem>.<ext>` file is written per format. Env: GIGASTT_FORMAT.
    #[arg(short, long, env = "GIGASTT_FORMAT", default_value = "txt,json")]
    pub(crate) format: String,

    /// Move each successfully transcribed source file into this directory
    /// (e.g. `--move-to done/`). Mutually exclusive with `--delete-source`.
    /// Env: GIGASTT_BATCH_MOVE_TO.
    #[arg(long, env = "GIGASTT_BATCH_MOVE_TO", conflicts_with = "delete_source")]
    pub(crate) move_to: Option<String>,

    /// Delete each successfully transcribed source file. Failed files are
    /// always left in place. Env: GIGASTT_BATCH_DELETE_SOURCE.
    #[arg(long, env = "GIGASTT_BATCH_DELETE_SOURCE", default_value_t = false)]
    pub(crate) delete_source: bool,

    /// Extra attempts per file after a failure, with a short backoff
    /// [default: 0 for transcribe-batch, 2 for watch]. Env: GIGASTT_BATCH_RETRIES.
    #[arg(long, env = "GIGASTT_BATCH_RETRIES")]
    pub(crate) retries: Option<u32>,

    /// Maximum characters per subtitle/caption line (SRT/VTT) [default: 80]
    #[arg(long, env = "GIGASTT_MAX_CHARS_PER_LINE")]
    pub(crate) max_chars_per_line: Option<usize>,

    /// Maximum words per subtitle/caption line (SRT/VTT) [default: 14]
    #[arg(long, env = "GIGASTT_MAX_WORDS_PER_LINE")]
    pub(crate) max_words_per_line: Option<usize>,

    /// Include per-word timestamps in Markdown output
    #[arg(long, env = "GIGASTT_WORD_TIMESTAMPS", default_value_t = false)]
    pub(crate) word_timestamps: bool,
}

impl OfflineEngineArgs {
    fn into_recipe(self) -> EngineRecipe {
        EngineRecipe::offline(
            self.model_dir,
            self.model_variant,
            self.punctuation,
            self.punct_model_dir,
            self.itn,
            self.hotwords_file,
            self.hotwords_default,
            self.hotwords_boost,
            self.vad,
            self.vad_threshold,
            self.vad_min_silence_ms,
            self.vad_model_dir,
            self.encoder_intra_threads,
            self.pool_size,
        )
    }
}

/// Apply the same subtitle and Markdown defaults across offline commands.
pub(crate) fn render_opts(
    max_chars: Option<usize>,
    max_words: Option<usize>,
    word_timestamps: bool,
) -> RenderOpts {
    let defaults = RenderOpts::default();
    RenderOpts {
        max_chars_per_line: max_chars.unwrap_or(defaults.max_chars_per_line),
        max_words_per_line: max_words.unwrap_or(defaults.max_words_per_line),
        include_word_timestamps: word_timestamps,
    }
}

/// Build the synchronous transcribe closure injected into the batch / watch
/// runners: check out a pool triplet (blocking — the runner calls it from a
/// blocking thread) and transcribe one file.
fn make_transcribe_fn(engine: inference::Engine) -> batch::TranscribeFn {
    std::sync::Arc::new(move |path: std::path::PathBuf| {
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("non-UTF-8 path: {}", path.display()))?;
        let mut guard = engine
            .pool
            .checkout_blocking()
            .map_err(|e| anyhow::anyhow!("session pool closed: {e}"))?;
        Ok(engine.transcribe_file(path_str, &mut guard)?)
    })
}

/// Cancellation token fired on SIGINT, shared by the batch / watch runners for
/// graceful shutdown (finish in-flight files, stop scheduling new ones).
fn ctrl_c_token() -> tokio_util::sync::CancellationToken {
    let token = tokio_util::sync::CancellationToken::new();
    let inner = token.clone();
    tokio::spawn(async move {
        match tokio::signal::ctrl_c().await {
            Ok(()) => inner.cancel(),
            Err(e) => tracing::warn!("Failed to listen for Ctrl-C: {e}"),
        }
    });
    token
}

/// Build the [`batch::BatchOptions`] shared by `transcribe-batch` and `watch`
/// from the parsed CLI flags.
fn build_batch_options(
    input_dir: String,
    output_dir: String,
    concurrency: usize,
    out: BatchOutputArgs,
) -> anyhow::Result<batch::BatchOptions> {
    Ok(batch::BatchOptions {
        input_dir: input_dir.into(),
        output_dir: output_dir.into(),
        formats: batch::parse_formats(&out.format).map_err(|e| anyhow::anyhow!("{e}"))?,
        render_opts: render_opts(
            out.max_chars_per_line,
            out.max_words_per_line,
            out.word_timestamps,
        ),
        move_to: out.move_to.map(Into::into),
        delete_source: out.delete_source,
        concurrency,
        retries: out.retries.unwrap_or(0),
    })
}

/// Validate explicit speaker attribution before model loading or file I/O.
pub(crate) fn validate_diarization_options(
    matches: &clap::ArgMatches,
    versioned_profile: bool,
) -> Result<(), GigasttError> {
    let Some(args) = matches.subcommand_matches("transcribe") else {
        return Ok(());
    };
    if !args.get_flag("diarization") {
        return Ok(());
    }
    let message = if versioned_profile {
        "--diarization supports legacy file profiles only"
    } else if args.get_flag("stereo_speakers") {
        "--diarization and --stereo-speakers are mutually exclusive"
    } else if args.get_one::<String>("codec").is_some() {
        "--diarization requires an encoded audio file without --codec"
    } else if !cfg!(feature = "diarization") {
        "--diarization requires a build with the diarization feature"
    } else {
        return Ok(());
    };
    Err(GigasttError::InvalidInput {
        message: message.into(),
    })
}

/// Load the selected directory engine once and return its request-slot count.
async fn directory_transcribe_fn(
    eng: OfflineEngineArgs,
    selection: Option<V4Selection>,
) -> anyhow::Result<(batch::TranscribeFn, usize)> {
    if let Some(selection) = selection {
        let transcribe =
            crate::v4_cli::batch_transcribe_fn(selection, eng.model_dir, eng.v4_gigaam_vad_model)
                .await?;
        return Ok((transcribe, 1));
    }
    let pool_size = eng.pool_size;
    let engine = eng.into_recipe().load_offline_engine().await?;
    Ok((make_transcribe_fn(engine), pool_size))
}

pub(crate) async fn run_transcribe_batch(
    args: TranscribeBatchArgs,
    selection: Option<V4Selection>,
) -> anyhow::Result<()> {
    let (transcribe, pool_size) = directory_transcribe_fn(args.engine, selection).await?;
    let opts = build_batch_options(args.input_dir, args.output_dir, pool_size, args.output)?;
    let summary = batch::run_batch(&opts, transcribe, ctrl_c_token()).await?;
    tracing::info!(
        processed = summary.processed,
        failed = summary.failed,
        skipped = summary.skipped,
        "batch finished"
    );
    if summary.interrupted {
        // Same contract as `download`: SIGINT exits 130.
        std::process::exit(130);
    }
    if summary.failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

pub(crate) async fn run_watch(
    args: WatchArgs,
    selection: Option<V4Selection>,
) -> anyhow::Result<()> {
    let (transcribe, pool_size) = directory_transcribe_fn(args.engine, selection).await?;
    let mut output = args.output;
    output.retries.get_or_insert(2);
    let opts = batch::WatchOptions {
        batch: build_batch_options(args.input_dir, args.output_dir, pool_size, output)?,
        poll_interval: std::time::Duration::from_millis(args.poll_interval_ms),
        settle_polls: args.settle_polls,
    };
    let summary = batch::run_watch(&opts, transcribe, ctrl_c_token()).await?;
    tracing::info!(
        processed = summary.processed,
        failed = summary.failed,
        "watch stopped"
    );
    if summary.failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}
