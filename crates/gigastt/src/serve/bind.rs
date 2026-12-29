//! Loopback bind gates for the API and metrics listeners.

use std::net::IpAddr;

/// Require explicit consent before exposing transcription beyond loopback.
pub(crate) fn ensure_bind_allowed(host: &str, bind_all_flag: bool) -> anyhow::Result<()> {
    if is_loopback_host(host) {
        return Ok(());
    }
    let env_opt_in = std::env::var("GIGASTT_ALLOW_BIND_ANY")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false);
    if bind_all_flag || env_opt_in {
        tracing::warn!(
            host = %host,
            "binding to non-loopback address — anyone on the network can reach this server"
        );
        return Ok(());
    }
    anyhow::bail!(
        "refusing to bind to '{host}': non-loopback addresses require \
         `--bind-all` (or env GIGASTT_ALLOW_BIND_ANY=1) to prevent accidental \
         public exposure of local transcription"
    )
}

/// The separate metrics socket bypasses CORS and rate limiting, so apply the same gate.
pub(crate) fn ensure_metrics_bind_allowed(
    metrics_enabled: bool,
    metrics_listen: &std::net::SocketAddr,
    bind_all_flag: bool,
) -> anyhow::Result<()> {
    if !metrics_enabled {
        return Ok(());
    }
    ensure_bind_allowed(&metrics_listen.ip().to_string(), bind_all_flag)
}

pub(crate) fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    if let Some(ip) = host.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
        return ip
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}
