#![cfg_attr(not(test), forbid(unsafe_code))]
#![cfg_attr(test, deny(unsafe_code))]
#![deny(unsafe_op_in_unsafe_fn)]

use clap::{Parser, Subcommand};
use gigastt::boot::{ItnMode, PunctuationMode, parse_itn_mode, parse_punctuation_mode};
use gigastt_core::model;
use gigastt_core::model::{ModelVariant, ProgressMode};
mod dispatch;

mod packaging;
mod serve;
mod transcribe_cmd;
mod v4_cli;
mod v4_pack;
use serve::ServeArgs;
use transcribe_cmd::{BatchOutputArgs, OfflineEngineArgs, OfflineModelArgs};
use v4_cli::FamilyArgs;

#[derive(Parser)]
#[command(
    name = "gigastt",
    version,
    about = "Local STT for audio files and live speech",
    after_help = "Try gigastt transcribe recording.wav or gigastt serve.\nUse --help for all options.",
    after_long_help = "Engine and post-processing options (--model-variant, --punctuation, --itn, --vad, ...) are defined on the subcommands, not at the top level.\nSee `gigastt serve --help` or `gigastt transcribe --help` for the full list."
)]
struct Cli {
    #[command(flatten)]
    family: FamilyArgs,
    /// Log level [default: info]
    #[arg(long, global = true, default_value = "info")]
    log_level: String,

    /// Never download missing models or other resources (GIGASTT_OFFLINE=1).
    #[arg(long, global = true)]
    offline: bool,

    #[command(subcommand)]
    command: Commands,
}

#[allow(clippy::large_enum_variant, reason = "One command per process")]
#[derive(Subcommand)]
enum Commands {
    /// Start a local HTTP and WebSocket server (downloads missing models)
    Serve(ServeArgs),

    /// Download model without starting server
    Download(DownloadArgs),

    /// Convert a local FP32 encoder to INT8 for packaging
    #[cfg(feature = "quantize")]
    Quantize {
        /// Recognition head to rebuild (otherwise detected from local files)
        #[arg(long, env = "GIGASTT_MODEL_VARIANT", value_parser = parse_model_variant)]
        model_variant: Option<ModelVariant>,

        /// Model directory holding the FP32 encoder source
        #[arg(long, default_value_t = model::default_model_dir())]
        model_dir: String,

        /// Force re-quantization even if INT8 model exists
        #[arg(long)]
        force: bool,

        #[arg(long, hide = true, conflicts_with = "quantize_conv")]
        skip_conv: bool,

        /// Experimental legacy recipe: also quantize Conv; may lose phrases and run slower.
        /// Env: GIGASTT_QUANTIZE_CONV (packaging only).
        #[arg(long, hide_short_help = true, env = "GIGASTT_QUANTIZE_CONV")]
        quantize_conv: bool,
    },

    /// Remove stale ONNX Runtime and CoreML caches
    CacheGc {
        /// Model directory
        #[arg(long, default_value_t = model::default_model_dir())]
        model_dir: String,

        /// Report reclaimable files without deleting or hardlinking
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Also hardlink content-identical files under the model dir
        /// (SHA-256 groups). Off by default — optimized_cache prune always runs.
        #[arg(long, default_value_t = false)]
        dedupe: bool,

        /// ORT cache to prune. Defaults to `<model-dir>/optimized_cache`.
        #[arg(long, env = "GIGASTT_OPTIMIZED_CACHE_DIR", value_name = "PATH")]
        optimized_cache_dir: Option<String>,
    },

    /// Transcribe an audio file to text or subtitles
    Transcribe(TranscribeArgs),
    /// Transcribe every audio file in a directory (offline, one-shot)
    TranscribeBatch(TranscribeBatchArgs),
    /// Watch a directory and transcribe new/changed audio files as they appear
    Watch(WatchArgs),
}

#[derive(clap::Args)]
struct DownloadArgs {
    /// Explicit signed v4 model pack to install.
    #[arg(long, value_parser = v4_pack::PACK_IDS, requires = "destination")]
    pack: Option<String>,

    /// New directory for the installed signed pack.
    #[arg(long, requires = "pack", value_name = "PATH")]
    destination: Option<std::path::PathBuf>,

    /// Use a local copy of the signed pack archive without network access.
    #[arg(
        long,
        requires = "pack",
        conflicts_with = "pack_index",
        value_name = "FILE"
    )]
    archive: Option<std::path::PathBuf>,

    /// Use a local supplemental pack index and neighboring volumes offline.
    #[arg(long, requires = "pack", value_name = "FILE")]
    pack_index: Option<std::path::PathBuf>,

    /// Model directory
    #[arg(long, default_value_t = model::default_model_dir())]
    model_dir: String,

    /// Download rnnt (bare text), e2e_rnnt (formatted), ml_ctc or ml_ctc_large (multilingual).
    #[arg(
        long,
        env = "GIGASTT_MODEL_VARIANT",
        default_value = "rnnt",
        value_parser = parse_model_variant
    )]
    model_variant: ModelVariant,

    /// Skip downloading the speaker diarization model
    #[cfg(feature = "diarization")]
    #[arg(long, default_value_t = false)]
    skip_diarization: bool,

    /// Print human progress to stderr or JSON events to stdout (one per line).
    #[arg(
        long,
        env = "GIGASTT_DOWNLOAD_PROGRESS",
        default_value = "human",
        value_parser = parse_progress_mode
    )]
    progress: ProgressMode,

    /// Also fetch the per-bucket palettized ANE (Core ML) encoder packages
    /// into `~/.gigastt/models/ane/` for the macOS Neural Engine backend.
    /// Requires a published ANE release.
    #[cfg(feature = "ane")]
    #[arg(long, default_value_t = false)]
    ane: bool,
}

fn finite<T: std::str::FromStr + Into<f64> + Copy>(input: &str) -> Result<T, &'static str> {
    input
        .parse::<T>()
        .ok()
        .filter(|v| (*v).into().is_finite())
        .ok_or("expected a finite number")
}

#[derive(clap::Args)]
struct HotwordArgs {
    /// Boost phrases from a file, one per line with an optional tab-separated weight.
    /// Blank lines and lines beginning with `#` are ignored.
    #[arg(long, env = "GIGASTT_HOTWORDS_FILE")]
    hotwords_file: Option<String>,

    /// Also bias the built-in Russian brand/acronym lexicon. Combined with
    /// any `--hotwords-file` phrases. Env: GIGASTT_HOTWORDS_DEFAULT.
    #[arg(long, env = "GIGASTT_HOTWORDS_DEFAULT", default_value_t = false)]
    hotwords_default: bool,

    /// Additive logit boost applied to hotword continuation tokens during
    /// greedy decode [default: 5.0]. Higher = stronger bias. No effect
    /// unless hotwords are configured. Env: GIGASTT_HOTWORDS_BOOST.
    #[arg(long, env = "GIGASTT_HOTWORDS_BOOST", value_parser = finite::<f32>)]
    hotwords_boost: Option<f32>,
}

#[derive(clap::Args)]
struct SileroArgs {
    /// VAD speech-probability threshold in [0,1] [default: 0.5]. Higher =
    /// stricter. No effect unless `--vad`. Env: GIGASTT_VAD_THRESHOLD.
    #[arg(long, env = "GIGASTT_VAD_THRESHOLD", value_parser = finite::<f32>)]
    vad_threshold: Option<f32>,

    /// Trailing silence (ms) to end a speech region or streaming segment
    /// with `--vad` [default: 500]. Env: GIGASTT_VAD_MIN_SILENCE_MS.
    #[arg(long, env = "GIGASTT_VAD_MIN_SILENCE_MS")]
    vad_min_silence_ms: Option<u32>,

    /// Directory holding the Silero VAD model (`silero_vad.onnx`). Defaults
    /// to `~/.gigastt/models/vad/`. Auto-downloaded when `--vad` is set and
    /// the model is absent. Env: GIGASTT_VAD_MODEL_DIR.
    #[arg(long, env = "GIGASTT_VAD_MODEL_DIR", default_value_t = model::default_vad_model_dir())]
    vad_model_dir: String,
}

#[derive(clap::Args)]
struct TranscribeArgs {
    /// Path to audio file (WAV, M4A, MP3, OGG, Opus, WebM, FLAC; raw telephony via --codec)
    file: String,

    #[command(flatten)]
    model: OfflineModelArgs,

    /// Punctuation + capitalization restoration: `on`, `off`, or `auto`.
    /// `auto` (default) enables it for `rnnt`, disables it for `e2e_rnnt`.
    /// Env: GIGASTT_PUNCTUATION.
    #[arg(
        long,
        env = "GIGASTT_PUNCTUATION",
        default_value = "auto",
        value_parser = parse_punctuation_mode
    )]
    punctuation: PunctuationMode,

    /// Directory holding the optional punctuation model. Defaults to
    /// `~/.gigastt/models/punct/`. Auto-downloaded from
    /// `ekhodzitsky/rupunct-small-onnx` when enabled and absent.
    /// Env: GIGASTT_PUNCT_MODEL_DIR.
    #[arg(
        long,
        env = "GIGASTT_PUNCT_MODEL_DIR",
        default_value_t = model::default_punct_model_dir()
    )]
    punct_model_dir: String,

    /// Inverse text normalization (Russian number-words → digits):
    /// `on`, `off`, or `auto`. `auto` (default) enables it for `rnnt`,
    /// disables it for `e2e_rnnt`. Runs before punctuation. Env: GIGASTT_ITN.
    #[arg(
        long,
        env = "GIGASTT_ITN",
        default_value = "auto",
        value_parser = parse_itn_mode
    )]
    itn: ItnMode,

    #[command(flatten)]
    hotwords: HotwordArgs,

    /// Voice activity detection: skip silence before decoding. Off by
    /// default; downloads the Silero VAD model (MIT) on first use. Env:
    /// GIGASTT_VAD.
    #[arg(long, env = "GIGASTT_VAD", default_value_t = false)]
    vad: bool,

    /// Optional local qualified GigaAM VAD ONNX, for v4 raw RNNT FP32 files only.
    /// Default off. Env: GIGASTT_V4_GIGAAM_VAD_MODEL.
    #[arg(long, env = "GIGASTT_V4_GIGAAM_VAD_MODEL", value_name = "PATH")]
    v4_gigaam_vad_model: Option<std::path::PathBuf>,

    #[command(flatten)]
    silero: SileroArgs,

    /// CPU encoder threads. Defaults to the logical CPU count for a single session.
    /// Setting 1 can slow down multi-core hosts. Ignored on CoreML and CUDA.
    #[arg(long, env = "GIGASTT_ENCODER_INTRA_THREADS")]
    encoder_intra_threads: Option<usize>,

    /// Max pooled triplets this file decode may hold to run overlapping
    /// 24 s windows in parallel. Default `1` is serial (one triplet, all
    /// cores). `2` loads two triplets and splits encoder threads across
    /// them. Env: GIGASTT_FILE_WINDOW_CONCURRENCY.
    #[arg(long, env = "GIGASTT_FILE_WINDOW_CONCURRENCY", default_value_t = 1)]
    file_window_concurrency: usize,

    /// Export as txt, json, srt, vtt or md
    #[arg(short, long, env = "GIGASTT_FORMAT", default_value = "txt")]
    format: String,

    /// Output file. When omitted, prints to stdout.
    #[arg(short, long, env = "GIGASTT_OUTPUT")]
    output: Option<String>,

    /// Maximum characters per subtitle/caption line (SRT/VTT) [default: 80]
    #[arg(long, env = "GIGASTT_MAX_CHARS_PER_LINE")]
    max_chars_per_line: Option<usize>,

    /// Maximum words per subtitle/caption line (SRT/VTT) [default: 14]
    #[arg(long, env = "GIGASTT_MAX_WORDS_PER_LINE")]
    max_words_per_line: Option<usize>,

    /// Include per-word timestamps in Markdown output
    #[arg(long, env = "GIGASTT_WORD_TIMESTAMPS", default_value_t = false)]
    word_timestamps: bool,

    /// Treat distinct left and right channels as separate speakers.
    #[arg(long, env = "GIGASTT_STEREO_SPEAKERS", default_value_t = false)]
    stereo_speakers: bool,

    /// Identify speakers with WeSpeaker (legacy encoded files up to 30 minutes).
    #[arg(long, env = "GIGASTT_DIARIZATION", default_value_t = false)]
    diarization: bool,

    /// Raw headerless telephony codec of the input file: `pcmu` (alias
    /// `ulaw`), `pcma` (alias `alaw`), or `g722`. When set, the file is
    /// decoded as a raw byte stream (RTP dump, Asterisk Monitor raw)
    /// instead of sniffing a container. Requires `--sample-rate`.
    /// Env: GIGASTT_CODEC.
    #[arg(long, env = "GIGASTT_CODEC", requires = "sample_rate")]
    codec: Option<String>,

    /// Sample rate (Hz) of a raw `--codec` input (typical telephony: 8000).
    /// G.722 decodes to its native 16 kHz; both 8000 (the SDP clock-rate
    /// convention) and 16000 are accepted for it. Env: GIGASTT_SAMPLE_RATE.
    #[arg(long, env = "GIGASTT_SAMPLE_RATE")]
    sample_rate: Option<u32>,
}

#[derive(clap::Args)]
struct TranscribeBatchArgs {
    /// Directory scanned recursively for audio files (WAV, MP3, M4A, OGG, FLAC, WebM)
    input_dir: String,

    /// Directory the `<stem>.<ext>` transcripts are written into
    output_dir: String,

    #[command(flatten)]
    engine: OfflineEngineArgs,

    #[command(flatten)]
    output: BatchOutputArgs,
}

#[derive(clap::Args)]
struct WatchArgs {
    /// Directory polled for audio files (WAV, MP3, M4A, OGG, FLAC, WebM). Files
    /// already present at startup are registered but not transcribed.
    input_dir: String,

    /// Directory the `<stem>.<ext>` transcripts are written into
    output_dir: String,

    #[command(flatten)]
    engine: OfflineEngineArgs,

    #[command(flatten)]
    output: BatchOutputArgs,

    /// Positive poll interval in milliseconds. The stability check waits
    /// for files still being copied into the directory.
    /// Env: GIGASTT_WATCH_POLL_INTERVAL_MS.
    #[arg(long, env = "GIGASTT_WATCH_POLL_INTERVAL_MS", default_value_t = 1000,
        value_parser = clap::value_parser!(u64).range(1..))]
    poll_interval_ms: u64,

    /// Consecutive polls with an identical size+mtime required before a
    /// file is scheduled [default: 2]. Env: GIGASTT_WATCH_SETTLE_POLLS.
    #[arg(long, env = "GIGASTT_WATCH_SETTLE_POLLS", default_value_t = 2)]
    settle_polls: u32,
}
/// clap value parser for `--model-variant`. Accepts `rnnt` / `e2e_rnnt` /
/// `ml_ctc` / `ml_ctc_large` (case-insensitive); see [`ModelVariant::from_str`].
fn parse_model_variant(s: &str) -> Result<ModelVariant, String> {
    s.parse()
}

/// Parse the `download --progress` value (`human` | `json`).
fn parse_progress_mode(s: &str) -> Result<ProgressMode, String> {
    s.parse()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dispatch::run().await
}

#[cfg(test)]
#[path = "tests/cli/mod.rs"]
mod cli_tests;
#[cfg(test)]
mod test_env;
