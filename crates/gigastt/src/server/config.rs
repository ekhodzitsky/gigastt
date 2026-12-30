//! Server configuration types, origin policy, and runtime limits.

use anyhow::Context;
use serde::Deserialize;

/// Supported input sample rates (Hz). Default is 48000 for backward
/// compatibility. Single source of truth for both the WebSocket `Ready`
/// payload and the REST `/v1/models` capabilities response.
pub(crate) const SUPPORTED_RATES: &[u32] = &[8000, 16000, 24000, 44100, 48000];
pub(crate) const DEFAULT_SAMPLE_RATE: u32 = 48000;

/// Derive the pool-backpressure retry hint from the configured checkout
/// timeout so the `Retry-After` header / `retry_after_ms` JSON field stay
/// consistent with the actual wait window.
pub(crate) fn pool_retry_after_ms(limits: &RuntimeLimits) -> u32 {
    limits
        .pool_checkout_timeout_secs
        .saturating_mul(1000)
        .min(u32::MAX as u64) as u32
}
pub(crate) fn pool_retry_after_secs(limits: &RuntimeLimits) -> u64 {
    limits.pool_checkout_timeout_secs
}

/// Origin policy for CORS + cross-origin deny middleware.
///
/// gigastt is a privacy-first local server: by default we deny cross-origin
/// requests outright so a malicious page cannot trigger transcription from a
/// logged-in user's microphone via a drive-by WebSocket. Loopback origins
/// (`localhost`, `127.0.0.1`, `[::1]`) are always permitted; additional origins
/// must be listed explicitly via `--allow-origin`, and the wildcard `*`
/// behavior is opt-in via `--cors-allow-any`.
#[derive(Debug, Clone, Default)]
pub struct OriginPolicy {
    /// When true, the server accepts ANY `Origin` and echoes `*` in the CORS
    /// response — matches the old v0.5.x behavior. Dangerous default-off.
    pub allow_any: bool,
    /// Exact-match allowlist (e.g. `https://app.example.com`). Case-insensitive.
    pub allowed_origins: Vec<String>,
}

impl OriginPolicy {
    /// Loopback-only default policy: cross-origin requests from non-local
    /// pages are denied until the operator adds explicit allowlist entries.
    pub fn loopback_only() -> Self {
        Self::default()
    }
}

#[derive(Debug)]
pub(crate) enum OriginVerdict {
    /// No `Origin` header — treat as a non-browser client (curl, native
    /// SDK). Opaque `null` is **not** this: sandboxed iframes and `data:`
    /// documents send it, and the default policy exists to stop that drive-by.
    AllowedNoEcho,
    /// Origin matches the policy; echo the exact string (or `*` if
    /// `allow_any` is on).
    Allowed(String),
    /// Origin present but not allowed — respond 403 before reaching the
    /// handler.
    Denied,
}

fn is_loopback_origin(origin: &str) -> bool {
    // Normalize once; compare lowercase prefixes. The prefix must be followed
    // by a port separator (`:`), a path (`/`), or end-of-string — otherwise
    // `http://localhost.evil.com` would be accepted as a DNS continuation of
    // the loopback hostname.
    let lowered = origin.to_ascii_lowercase();
    const HOST_PREFIXES: &[&str] = &[
        "http://localhost",
        "https://localhost",
        "http://127.0.0.1",
        "https://127.0.0.1",
        "http://[::1]",
        "https://[::1]",
    ];
    HOST_PREFIXES.iter().any(|p| match lowered.strip_prefix(p) {
        None => false,
        Some(rest) => rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'),
    })
}

impl OriginPolicy {
    pub(crate) fn evaluate(&self, origin: Option<&str>) -> OriginVerdict {
        let Some(origin) = origin else {
            return OriginVerdict::AllowedNoEcho;
        };
        // Browsers send `Origin: null` from sandboxed iframes and `data:`
        // documents. That is still a cross-origin drive-by against a
        // loopback server — deny it. Native clients omit the header entirely.
        if origin.eq_ignore_ascii_case("null") {
            return OriginVerdict::Denied;
        }
        if self.allow_any || is_loopback_origin(origin) {
            return OriginVerdict::Allowed(origin.to_string());
        }
        if self
            .allowed_origins
            .iter()
            .any(|a| a.eq_ignore_ascii_case(origin))
        {
            return OriginVerdict::Allowed(origin.to_string());
        }
        OriginVerdict::Denied
    }
}

// One schema for effective limits, TOML defaults and explicit startup values.
macro_rules! limit_fields {
    ($( $(#[$doc:meta])* $field:ident: $ty:ty = $default:expr, )*) => {
        /// Effective limits shared by request handlers and new WebSocket sessions.
        #[derive(Debug, Clone)]
        pub struct RuntimeLimits { $( $(#[$doc])* pub $field: $ty, )* }

        /// TOML configuration. Omitted keys use the same defaults as RuntimeLimits.
        #[derive(Debug, Clone, Deserialize)]
        #[serde(default)]
        pub struct RuntimeLimitsConfig { $( $(#[$doc])* pub $field: $ty, )* }

        /// Explicit startup settings that take precedence on every configuration read.
        #[derive(Default, Clone, Copy)]
        pub struct LimitOverrides { $( $(#[$doc])* pub $field: Option<$ty>, )* }

        impl Default for RuntimeLimitsConfig {
            fn default() -> Self { Self { $($field: $default,)* } }
        }

        impl Default for RuntimeLimits {
            fn default() -> Self { RuntimeLimitsConfig::default().into() }
        }

        impl From<RuntimeLimitsConfig> for RuntimeLimits {
            fn from(config: RuntimeLimitsConfig) -> Self { Self { $($field: config.$field,)* } }
        }

        impl LimitOverrides {
            /// Apply only specified values, including explicit zero and false.
            pub fn apply(&self, limits: &mut RuntimeLimits) {
                $(if let Some(value) = self.$field { limits.$field = value; })*
            }
        }
    };
}

limit_fields! {
    /// WebSocket idle timeout. If no frame arrives within this window the
    /// server closes the connection. Default: 300s.
    idle_timeout_secs: u64 = 300,
    /// Maximum WebSocket frame / message size in bytes. Default: 512 KiB.
    ws_frame_max_bytes: usize = 512 * 1024,
    /// Maximum REST request body in bytes. Default: 50 MiB.
    body_limit_bytes: usize = 50 * 1024 * 1024,
    /// Per-IP rate limit: requests-per-minute. `0` disables the limiter
    /// (default). Applies to /v1/* and /v1/ws; /health is exempt.
    rate_limit_per_minute: u32 = 0,
    /// Max burst size before the token bucket starts refilling.
    rate_limit_burst: u32 = 10,
    /// Maximum wall-clock duration of a single WebSocket session (seconds).
    /// `0` disables the cap entirely (not recommended — a silence-streaming
    /// client would hold a triplet forever). Default: 3600 (1 hour).
    max_session_secs: u64 = 3600,
    /// Grace window (seconds) after the shutdown signal during which in-flight
    /// WebSocket / SSE tasks may emit their final frames and close cleanly.
    /// Values of `0` are clamped to `1` to avoid a no-op drain. Default: 10.
    shutdown_drain_secs: u64 = 10,
    /// Pool checkout timeout (seconds). REST and WebSocket handlers wait this
    /// long for a free session triplet before returning 503 / `timeout`.
    /// The `Retry-After` hint echoes the same value. Server startup clamps
    /// zero to one second. Default: 30.
    pool_checkout_timeout_secs: u64 = 30,
    /// Seconds without inference progress before cancellation (default 600,
    /// `0` disables). Each completed decode window resets the deadline.
    /// A stall triggers `inference_timeout` (REST 504 or a failed job) and
    /// requests release of the pooled triplet at the next window boundary.
    inference_timeout_secs: u64 = 600,
    /// Decoded file duration limit in seconds. Exceeding it returns 413 `audio_too_long`.
    /// Zero (default) leaves windowed paths including VAD, WAVE and Ogg Opus unlimited.
    /// Whole-buffer paths (diarization, split channels and raw telephony) always
    /// retain their own safety ceiling of about 30 minutes.
    max_audio_secs: u64 = 0,
    /// Whether the asynchronous `/v1/jobs` API is enabled. Off by default so
    /// existing single-user installs see no change.
    jobs_enabled: bool = false,
    /// TTL in seconds for completed/failed/cancelled jobs before eviction.
    /// Default: 3600 (1 hour).
    jobs_ttl_secs: u64 = 3600,
    /// Maximum number of jobs kept in memory (queued + finished). When full,
    /// POST /v1/jobs returns 429 + Retry-After. Default: 100.
    jobs_max: usize = 100,
    /// Soft admission threshold for queued and processing uploads (default 512 MiB).
    /// When bytes already buffered reach this threshold, new jobs get 429 with
    /// `Retry-After`. One upload can cross it, subject to `body_limit_bytes`.
    /// Terminal jobs release their bytes but still count toward `jobs_max`.
    jobs_max_bytes: usize = 512 * 1024 * 1024,
    /// Maximum retry attempts for a job that panics. Default: 3.
    jobs_retry: u32 = 3,
}

impl RuntimeLimits {
    /// Reject an empty burst only when per-IP rate limiting is enabled.
    pub fn validate_rate_limit(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.rate_limit_per_minute == 0 || self.rate_limit_burst > 0,
            "--rate-limit-burst must be > 0 when --rate-limit-per-minute is enabled"
        );
        Ok(())
    }

    /// Normalize the checkout wait before handlers or admission copy limits.
    pub(crate) fn normalize_pool_checkout_timeout(&mut self) {
        if self.pool_checkout_timeout_secs == 0 {
            tracing::warn!("Clamping pool_checkout_timeout_secs=0 to 1 second");
            self.pool_checkout_timeout_secs = 1;
        }
    }

    /// The opt-in audio-length limit as the `Option<f64>` seconds the core
    /// request expects: `0` maps to `None` (unlimited), any positive value to
    /// `Some(secs)`.
    pub fn max_audio_secs_opt(&self) -> Option<f64> {
        (self.max_audio_secs != 0).then_some(self.max_audio_secs as f64)
    }
}

/// Load runtime limits from a TOML config file.
pub fn load_config_file(path: &std::path::Path) -> anyhow::Result<RuntimeLimits> {
    read_config::<RuntimeLimitsConfig>(path).map(Into::into)
}

#[cfg(any(unix, test))]
pub(super) fn load_reload_config(
    path: &std::path::Path,
    active: &RuntimeLimits,
    overrides: LimitOverrides,
) -> anyhow::Result<RuntimeLimits> {
    // The router and queue are built at startup. Only an omitted key inherits their mode.
    let mut table: toml::Table = read_config(path)?;
    table
        .entry("jobs_enabled")
        .or_insert(active.jobs_enabled.into());
    let config: RuntimeLimitsConfig = table.try_into()?;
    let mut limits = RuntimeLimits::from(config);
    overrides.apply(&mut limits);
    // The HTTP body cap, drain deadline and job store are fixed at startup.
    anyhow::ensure!(
        limits.jobs_enabled == active.jobs_enabled
            && limits.jobs_max == active.jobs_max
            && limits.jobs_max_bytes == active.jobs_max_bytes
            && limits.jobs_ttl_secs == active.jobs_ttl_secs
            && limits.jobs_retry == active.jobs_retry
            && limits.body_limit_bytes == active.body_limit_bytes
            && limits.shutdown_drain_secs == active.shutdown_drain_secs,
        "changing jobs_*, body_limit_bytes or shutdown_drain_secs requires a restart"
    );
    limits.validate_rate_limit()?;
    limits.normalize_pool_checkout_timeout();
    Ok(limits)
}

fn read_config<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> anyhow::Result<T> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file: {}", path.display()))?;
    toml::from_str(&content)
        .with_context(|| format!("Failed to parse config file: {}", path.display()))
}

/// Default bind address for the Prometheus `/metrics` listener — loopback
/// only. Metrics live on their own port so they are never behind the primary
/// CORS allowlist or per-IP rate limiter; operators expose this port
/// deliberately (e.g. to a Prometheus scraper).
pub fn default_metrics_listen() -> std::net::SocketAddr {
    std::net::SocketAddr::from(([127, 0, 0, 1], 9090))
}

/// Server runtime configuration. `run_with_config` is the canonical entry
/// point; `run` / `run_with_shutdown` remain as thin wrappers for callers
/// that only need the pre-0.6 positional parameters.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// TCP port to listen on.
    pub port: u16,
    /// Bind address (e.g. `"127.0.0.1"` for loopback-only or `"0.0.0.0"` for all interfaces).
    pub host: String,
    /// Cross-origin request policy (loopback-only by default).
    pub origin_policy: OriginPolicy,
    /// Runtime limits (timeouts, body sizes, rate-limiting parameters).
    pub limits: RuntimeLimits,
    /// Expose Prometheus metrics. Off by default — keeps the server quiet for
    /// single-user local installs. When on, `/metrics` is served on a
    /// *separate* listener ([`ServerConfig::metrics_listen`]), never on the
    /// primary port, so it is not gated by the CORS allowlist or rate limiter.
    pub metrics_enabled: bool,
    /// Bind address for the Prometheus `/metrics` listener — a separate
    /// loopback socket (default `127.0.0.1:9090`), not the primary port. Only
    /// consulted when `metrics_enabled` is true.
    pub metrics_listen: std::net::SocketAddr,
    /// Trust `X-Forwarded-For` / `X-Real-IP` for rate-limit IP extraction.
    pub trust_proxy: bool,
    /// Path to TOML config file for runtime limits (reloaded on SIGHUP).
    pub config_path: Option<std::path::PathBuf>,
    /// Size of the triplet pool reserved for batch REST / job transcription.
    /// Split off from the interactive pool so long files can't starve WS/SSE.
    pub batch_pool_size: usize,
}

impl ServerConfig {
    /// Listen on `127.0.0.1` at the supplied port with loopback-only origins,
    /// default runtime limits and metrics disabled.
    pub fn local(port: u16) -> Self {
        Self::for_bind("127.0.0.1", port)
    }

    pub(super) fn for_bind(host: &str, port: u16) -> Self {
        Self {
            port,
            host: host.to_owned(),
            origin_policy: OriginPolicy::loopback_only(),
            limits: RuntimeLimits::default(),
            metrics_enabled: false,
            metrics_listen: default_metrics_listen(),
            trust_proxy: false,
            config_path: None,
            batch_pool_size: 0,
        }
    }
}

#[cfg(test)]
mod tests;
