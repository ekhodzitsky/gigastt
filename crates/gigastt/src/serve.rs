//! Command-line options for `gigastt serve`.

mod bind;
pub(crate) mod help;
mod startup;

use crate::{HotwordArgs, SileroArgs};
pub(crate) use bind::{ensure_bind_allowed, ensure_metrics_bind_allowed};
use clap::{Args, ValueEnum};
use gigastt::boot::{ItnMode, PunctuationMode, parse_itn_mode, parse_punctuation_mode};
use gigastt_core::model::{self, ModelVariant};
pub(crate) use startup::run_serve;

/// Explicit options take precedence over profile defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum ServeProfile {
    /// Stock defaults (pool=2, VAD off unless `--vad`).
    #[default]
    Default,
    /// Low-RAM / single-stream hosts: pool-size 1 + VAD on (unless overridden).
    Edge,
}

/// CLI arguments for `gigastt serve`.
#[derive(Args)]
pub(crate) struct ServeArgs {
    /// Port to listen on
    #[arg(short, long, default_value_t = 9876)]
    pub(crate) port: u16,

    /// Bind address. Loopback by default; non-loopback requires `--bind-all`.
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) host: String,

    /// Model directory
    #[arg(long, default_value_t = model::default_model_dir())]
    pub(crate) model_dir: String,

    /// Optional verified GigaAM VAD ONNX for raw v4 RNNT FP32 server files.
    #[arg(long, env = "GIGASTT_V4_FILE_VAD_MODEL", value_name = "PATH")]
    pub(crate) v4_file_vad_model: Option<std::path::PathBuf>,

    /// Verified native same-family streaming pack, separate from the file pack.
    /// Enables only the explicit native WebSocket dialect; no download.
    #[arg(long, env = "GIGASTT_V4_STREAMING_MODEL_DIR", value_name = "PATH")]
    pub(crate) v4_streaming_model_dir: Option<std::path::PathBuf>,

    /// Default native v4 context in milliseconds: 160, 320 or 640 (default 320).
    #[arg(
        long,
        env = "GIGASTT_V4_STREAMING_FUTURE_CONTEXT_MS",
        requires = "v4_streaming_model_dir"
    )]
    pub(crate) v4_streaming_future_context_ms: Option<u16>,

    /// Cached ml_ctc_large directory for optional RNNT streaming confirmation.
    /// No automatic download. Requires CPU RNNT, pool/min-size 1, batch 0,
    /// encoder threads 1, stable-prefix on, auto endpoint and VAD off.
    #[arg(long, env = "GIGASTT_STREAM_CTC_MODEL_DIR")]
    pub(crate) stream_ctc_model_dir: Option<String>,

    /// Deploy profile: `default` (stock) or `edge` (pool-size 1 + VAD when
    /// those flags are left at defaults). Explicit `--pool-size` / `--vad`
    /// always win. Env: GIGASTT_PROFILE.
    #[arg(long, env = "GIGASTT_PROFILE", value_enum, default_value_t = ServeProfile::Default)]
    pub(crate) profile: ServeProfile,

    /// Recognition head to use. Omit to auto-detect from the model
    /// directory: if a model is already installed its variant is used as-is
    /// (no download). Only required when the directory is empty or you want
    /// to switch variants. `rnnt` (lower WER, bare lowercase), `e2e_rnnt`
    /// (punctuation / casing / ITN), or `ml_ctc` / `ml_ctc_large` (GigaAM
    /// Multilingual charwise CTC, 220M / 600M — ru/en/kk/ky/uz, bare
    /// lowercase). Env: GIGASTT_MODEL_VARIANT.
    #[arg(
            long,
            env = "GIGASTT_MODEL_VARIANT",
            value_parser = crate::parse_model_variant
        )]
    pub(crate) model_variant: Option<ModelVariant>,

    /// ORT execution provider. `auto` (default) uses the provider compiled
    /// into this binary and may fall back to CPU if CoreML or CUDA cannot
    /// run. `cpu`, `coreml`, and `cuda` are exact: boot fails when that
    /// provider is not in the build or when warmup would otherwise move the
    /// whole pool onto CPU. The provider that actually loaded is logged and
    /// reported by `GET /v1/models`. Env: GIGASTT_EXECUTION_PROVIDER.
    #[arg(
        long,
        env = "GIGASTT_EXECUTION_PROVIDER",
        default_value = "auto",
        value_parser = gigastt_core::ExecutionProviderChoice::parse
    )]
    pub(crate) execution_provider: gigastt_core::ExecutionProviderChoice,

    /// Punctuation + capitalization restoration: `on`, `off`, or `auto`.
    /// `auto` (default) enables it for the `rnnt` head (bare output) and
    /// disables it for `e2e_rnnt` (already punctuated). Requires the punct
    /// model in `--punct-model-dir`; missing model → bare text + a warning.
    /// Env: GIGASTT_PUNCTUATION.
    #[arg(
            long,
            env = "GIGASTT_PUNCTUATION",
            default_value = "auto",
            value_parser = parse_punctuation_mode
        )]
    pub(crate) punctuation: PunctuationMode,

    /// Directory holding the optional punctuation model
    /// (`rupunct_small_int8.onnx`, `tokenizer.json`, `config.json`).
    /// Defaults to `~/.gigastt/models/punct/`. Auto-downloaded from
    /// `ekhodzitsky/rupunct-small-onnx` when enabled and absent.
    /// Env: GIGASTT_PUNCT_MODEL_DIR.
    #[arg(
            long,
            env = "GIGASTT_PUNCT_MODEL_DIR",
            default_value_t = model::default_punct_model_dir()
        )]
    pub(crate) punct_model_dir: String,

    /// Inverse text normalization (Russian number-words → digits):
    /// `on`, `off`, or `auto`. `auto` (default) enables it for the `rnnt`
    /// head (spells numbers as words) and disables it for `e2e_rnnt`
    /// (ITN already baked in). Runs before punctuation. Env: GIGASTT_ITN.
    #[arg(
            long,
            env = "GIGASTT_ITN",
            default_value = "auto",
            value_parser = parse_itn_mode
        )]
    pub(crate) itn: ItnMode,

    #[command(flatten)]
    pub(crate) hotwords: HotwordArgs,

    /// Voice activity detection: skip silence in file transcription and
    /// finalize streaming segments on detected trailing silence. Off by
    /// default; downloads the Silero VAD model (MIT) on first use. Env:
    /// GIGASTT_VAD.
    #[arg(long, env = "GIGASTT_VAD", default_value_t = false)]
    pub(crate) vad: bool,

    #[command(flatten)]
    pub(crate) silero: SileroArgs,

    /// Directory for the CPU encoder's ORT optimized-graph cache
    /// (`*_optimized.ort`). Defaults to `<model-dir>/optimized_cache`; set this
    /// (e.g. to a systemd `CacheDirectory`) when the model directory is
    /// read-only. An unwritable cache dir is skipped with a warning instead of
    /// failing boot. Only used by the CPU ort backend. Env:
    /// GIGASTT_OPTIMIZED_CACHE_DIR.
    #[arg(long, env = "GIGASTT_OPTIMIZED_CACHE_DIR", value_name = "PATH")]
    pub(crate) optimized_cache_dir: Option<String>,

    /// Streaming utterance-end policy for WebSocket sessions.
    /// `auto` (default): VAD silence if `--vad`, else decoder blank-run (~0.6 s).
    /// `assistant`: only VAD silence ends utterances (use with `--vad`); blank-run
    /// is ignored — preferred for voice-command clients like Irene.
    /// `manual`: only client `stop` ends utterances.
    /// The encoder window cap never emits `final` under any mode.
    /// Env: GIGASTT_ENDPOINT_MODE. Overridable per session via WS configure.
    #[arg(
            long,
            env = "GIGASTT_ENDPOINT_MODE",
            value_parser = ["auto", "assistant", "manual"],
            default_value = "auto"
        )]
    pub(crate) endpoint_mode: String,

    /// Decoder blank-run duration in ms for auto mode without VAD, not acoustic
    /// silence. Rounded up to 40 ms frames; actual finalization follows decode
    /// strides. Use VAD/manual for longer pauses. Env: GIGASTT_ENDPOINT_SILENCE_MS.
    #[arg(long, env = "GIGASTT_ENDPOINT_SILENCE_MS", default_value_t = 600,
        value_parser = clap::value_parser!(u32).range(40..=2000))]
    pub(crate) endpoint_silence_ms: u32,

    /// Max retained streaming encoder window in seconds (WebSocket / SSE).
    /// Re-decoding the whole window every 0.8 s stride bounds WER on phrases
    /// longer than the window: raising this (e.g. 7.5) improves long-phrase
    /// streaming WER at a linear per-stride encoder-cost increase. Clamped to
    /// 2.4–30. Env: GIGASTT_STREAM_MAX_WINDOW_SECS.
    #[arg(long, env = "GIGASTT_STREAM_MAX_WINDOW_SECS", default_value_t = 2.5, value_parser = crate::finite::<f64>)]
    pub(crate) stream_max_window_secs: f64,

    /// At the window cap, commit only the prefix two consecutive decodes agree on.
    /// Words near the boundary remain revisable until both decodes agree.
    /// Enabled by default. Use `--stream-stable-prefix=false` to disable.
    #[arg(long, env = "GIGASTT_STREAM_STABLE_PREFIX", action = clap::ArgAction::Set,
        num_args = 0..=1, require_equals = true, default_missing_value = "true",
        default_value_t = true)]
    pub(crate) stream_stable_prefix: bool,

    /// Number of concurrent inference sessions. The INT8 encoder is
    /// memory-mapped and shared; budget **resident** footprint (~46 MB at
    /// `--pool-size 1`, ~66 MB at the default 2; ~20 MB per extra slot).
    /// `ps` RSS is higher (~277 / ~510 MB) because it counts the mapping.
    /// Edge / low-RAM: `--pool-size 1` (full cores for one job). Pool > 1
    /// can cost ~10–20% single-job RTF because encoder threads split across
    /// slots. CLI-only (no `GIGASTT_POOL_SIZE`). The server auto-caps by
    /// available RAM at load and logs a warning if it clamps.
    #[arg(long, default_value_t = 2)]
    pub(crate) pool_size: usize,

    /// Minimum session triplets that must load for the server to boot. When
    /// `1 <= min < pool_size` and some triplets fail (e.g. low memory), the
    /// server starts on a degraded pool with a warning instead of failing.
    /// Clamped to `1..=pool_size` [default: 1].
    #[arg(long, env = "GIGASTT_POOL_MIN_SIZE", default_value_t = 1)]
    pub(crate) pool_min_size: usize,

    /// Triplets reserved for batch REST file transcription, split off from
    /// `--pool-size` so a long file job can't starve WebSocket / SSE
    /// streaming. `0` disables the split (REST shares the interactive pool);
    /// clamped to leave at least one interactive triplet [default: 0].
    #[arg(long, env = "GIGASTT_BATCH_POOL_SIZE", default_value_t = 0)]
    pub(crate) batch_pool_size: usize,

    /// Enable the asynchronous `/v1/jobs` API for long-file and batch
    /// transcription. Off by default; when disabled the `/v1/jobs` routes
    /// are not registered and return 404. Env: GIGASTT_ENABLE_JOBS.
    #[arg(long, env = "GIGASTT_ENABLE_JOBS", default_value_t = false)]
    pub(crate) enable_jobs: bool,

    /// Experimental two-second zero context for full native mono /jobs windows.
    /// Requires CPU INT8 RNNT, serial windows, VAD off and no hotwords.
    #[arg(long, env = "GIGASTT_JOBS_FILE_ZERO_CONTEXT", default_value_t = false)]
    pub(crate) jobs_file_zero_context: bool,

    /// TTL in seconds for finished/failed/cancelled jobs before eviction
    /// from the in-memory store [default: 3600]. Env: GIGASTT_JOBS_TTL_SECS.
    #[arg(long, env = "GIGASTT_JOBS_TTL_SECS")]
    pub(crate) jobs_ttl_secs: Option<u64>,

    /// Maximum number of jobs kept in memory (queued + finished). When full,
    /// POST /v1/jobs returns 429 + Retry-After [default: 100].
    /// Env: GIGASTT_JOBS_MAX.
    #[arg(long, env = "GIGASTT_JOBS_MAX")]
    pub(crate) jobs_max: Option<usize>,

    /// Soft byte budget for queued and processing uploads. One upload can
    /// exceed it. While buffered bytes meet or exceed the budget, new jobs
    /// get 429 + Retry-After [default: 536870912 = 512 MiB].
    /// Env: GIGASTT_JOBS_MAX_BYTES.
    #[arg(long, env = "GIGASTT_JOBS_MAX_BYTES")]
    pub(crate) jobs_max_bytes: Option<usize>,

    /// Maximum retry attempts for a job that panics [default: 3].
    /// Env: GIGASTT_JOBS_RETRY.
    #[arg(long, env = "GIGASTT_JOBS_RETRY")]
    pub(crate) jobs_retry: Option<u32>,

    /// CPU threads per encoder. By default, sessions share the logical cores.
    /// The server caps the total at the logical CPU count. Setting 1 can slow
    /// down multi-core hosts. Ignored on CoreML and CUDA.
    #[arg(long, env = "GIGASTT_ENCODER_INTRA_THREADS")]
    pub(crate) encoder_intra_threads: Option<usize>,

    /// Sessions per file. Use 2 with --pool-size 2 to decode overlapping
    /// windows in parallel when a spare slot is available. Files never wait
    /// for extra slots. WebSocket sessions are unaffected.
    #[arg(long, env = "GIGASTT_FILE_WINDOW_CONCURRENCY", default_value_t = 1)]
    pub(crate) file_window_concurrency: usize,

    /// Explicitly acknowledge binding to a non-loopback address.
    /// Can also be enabled via `GIGASTT_ALLOW_BIND_ANY=1`.
    /// Without this flag the server refuses to listen on anything other than
    /// 127.0.0.1 / ::1 / localhost to prevent accidental public exposure.
    #[arg(long, default_value_t = false)]
    pub(crate) bind_all: bool,

    /// Additional Origin allowed to call the REST / WebSocket API (repeatable).
    /// Loopback origins (localhost, 127.0.0.1, ::1) are always allowed.
    /// Match is exact and case-insensitive, e.g. `https://app.example.com`.
    #[arg(long = "allow-origin", value_name = "URL")]
    pub(crate) allow_origin: Vec<String>,

    /// Echo `Access-Control-Allow-Origin: *` and accept any cross-origin
    /// caller. Disabled by default — every non-loopback Origin must be
    /// listed explicitly via `--allow-origin` unless this flag is set.
    #[arg(long, default_value_t = false)]
    pub(crate) cors_allow_any: bool,

    /// WebSocket idle timeout in seconds [default: 300].
    /// Server closes the connection when no frame arrives within this window.
    #[arg(long, env = "GIGASTT_IDLE_TIMEOUT_SECS")]
    pub(crate) idle_timeout_secs: Option<u64>,

    /// Maximum WebSocket frame / message size in bytes [default: 524288].
    #[arg(long, env = "GIGASTT_WS_FRAME_MAX_BYTES")]
    pub(crate) ws_frame_max_bytes: Option<usize>,

    /// Maximum REST request body size in bytes [default: 52428800].
    #[arg(long, env = "GIGASTT_BODY_LIMIT_BYTES")]
    pub(crate) body_limit_bytes: Option<usize>,

    /// Per-IP rate limit — requests per minute. 0 = off [default: 0].
    #[arg(long, env = "GIGASTT_RATE_LIMIT_PER_MINUTE")]
    pub(crate) rate_limit_per_minute: Option<u32>,

    /// Rate-limit burst size [default: 10].
    #[arg(long, env = "GIGASTT_RATE_LIMIT_BURST")]
    pub(crate) rate_limit_burst: Option<u32>,

    /// Expose Prometheus metrics. Off by default — keeps the server quiet
    /// for single-user installs. When on, `/metrics` is served on a
    /// separate loopback listener (see `--metrics-listen`), never on the
    /// primary port, so it is not gated by the CORS allowlist or limiter.
    #[arg(long, env = "GIGASTT_METRICS", default_value_t = false)]
    pub(crate) metrics: bool,

    /// Bind address for the separate Prometheus `/metrics` listener
    /// [default: 127.0.0.1:9090]. Loopback by default; expose it
    /// deliberately to a scraper. Only used when `--metrics` is set.
    #[arg(long, env = "GIGASTT_METRICS_LISTEN")]
    pub(crate) metrics_listen: Option<std::net::SocketAddr>,

    /// Maximum wall-clock duration of a single WebSocket session in seconds.
    /// 0 disables the cap (not recommended) [default: 3600].
    #[arg(long, env = "GIGASTT_MAX_SESSION_SECS")]
    pub(crate) max_session_secs: Option<u64>,

    /// Grace window in seconds after shutdown during which in-flight
    /// sessions may emit Final frames. 0 is clamped to 1 [default: 10].
    #[arg(long, env = "GIGASTT_SHUTDOWN_DRAIN_SECS")]
    pub(crate) shutdown_drain_secs: Option<u64>,

    /// Pool checkout timeout in seconds. Handlers wait this long for a
    /// free session triplet before returning 503 [default: 30]. 0 is clamped to 1.
    #[arg(long, env = "GIGASTT_POOL_CHECKOUT_TIMEOUT_SECS")]
    pub(crate) pool_checkout_timeout_secs: Option<u64>,

    /// Per-request inference timeout in seconds. A run exceeding this
    /// returns `inference_timeout`; `0` disables [default: 600].
    #[arg(long, env = "GIGASTT_INFERENCE_TIMEOUT_SECS")]
    pub(crate) inference_timeout_secs: Option<u64>,

    /// Maximum decoded audio length in seconds for file transcription.
    /// `0` (default) means no limit — a file of any length transcribes,
    /// since the default path decodes in bounded windows. Audio longer than
    /// a positive value is rejected with HTTP 413 `audio_too_long`. The
    /// whole-buffer paths (diarization, `channels=split`, telephony)
    /// keep a ~30-minute safety ceiling regardless [default: 0].
    #[arg(long, env = "GIGASTT_MAX_AUDIO_SECS")]
    pub(crate) max_audio_secs: Option<u64>,

    /// Trust `X-Forwarded-For` and `X-Real-IP` headers for rate-limit IP
    /// extraction. When enabled, the direct peer must be loopback, RFC1918,
    /// IPv6 unique-local, or IPv6 link-local; otherwise headers are ignored.
    #[arg(long, env = "GIGASTT_TRUST_PROXY", default_value_t = false)]
    pub(crate) trust_proxy: bool,

    /// Path to TOML config file for runtime limits (reloaded on SIGHUP)
    #[arg(long)]
    pub(crate) config: Option<String>,
}

#[cfg(test)]
mod tests;
