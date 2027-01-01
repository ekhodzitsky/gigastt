//! Initial settings and the policies retained across engine and SIGHUP reloads.
use super::super::{
    RuntimeLimits, ServerConfig, config::LimitOverrides, http::AppState, rate_limit::RateLimiter,
};
use super::{Engine, ServerStartup, http};
use anyhow::{Context, Result};
use arc_swap::ArcSwapOption;
use std::{sync::Arc, time::Duration};

pub(super) struct ConfiguredServer {
    pub config: ServerConfig,
    pub startup: ServerStartup,
}

impl ServerStartup {
    pub(super) fn configure(self, mut config: ServerConfig) -> Result<ConfiguredServer> {
        self.overrides.apply(&mut config.limits);
        config.limits.validate_rate_limit()?;
        anyhow::ensure!(
            !self.jobs_file_zero_context || config.limits.jobs_enabled,
            "--jobs-file-zero-context requires --enable-jobs"
        );
        Ok(ConfiguredServer {
            config,
            startup: self,
        })
    }
}

pub(super) fn check_job_context(engine: Engine) -> Result<Engine> {
    engine
        .validate_file_zero_context()
        .context("--jobs-file-zero-context")?;
    Ok(engine)
}

pub(super) fn checked_builder(
    builder: Option<http::EngineBuilder>,
    enabled: bool,
) -> Option<http::EngineBuilder> {
    let build = builder?;
    if !enabled {
        return Some(build);
    }
    Some(Arc::new(move || check_job_context(build()?)))
}

type LiveLimiter = Arc<ArcSwapOption<RateLimiter>>;

pub(super) fn start(
    config: &ServerConfig,
    state: &AppState,
    _overrides: LimitOverrides,
) -> Option<LiveLimiter> {
    // A reloadable listener needs the layer even when its initial limit is zero.
    let initial = configured_limiter(&config.limits);
    let limiter = (initial.is_some() || (cfg!(unix) && config.config_path.is_some()))
        .then(|| Arc::new(ArcSwapOption::from(initial)));
    #[cfg(unix)]
    tokio::spawn(watch_config(
        config.config_path.clone().map(|path| (path, _overrides)),
        state.limits.clone(),
        limiter.clone(),
        state.shutdown.clone(),
    ));
    let limiter = limiter?;
    tokio::spawn(evict_stale(limiter.clone(), state.shutdown.clone()));
    Some(limiter)
}

async fn evict_stale(limiter: LiveLimiter, shutdown: tokio_util::sync::CancellationToken) {
    let mut ticker = tokio::time::interval(Duration::from_secs(60));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => break,
            _ = ticker.tick() => {
                if let Some(active) = limiter.load().as_ref() {
                    active.evict_stale(Duration::from_secs(300));
                }
            }
        }
    }
}

fn configured_limiter(limits: &RuntimeLimits) -> Option<Arc<RateLimiter>> {
    let rpm = limits.rate_limit_per_minute;
    (rpm > 0).then(|| {
        let burst = limits.rate_limit_burst;
        let limiter = RateLimiter::new(rpm, burst);
        let interval_ms = limiter.interval_ms();
        tracing::info!(rpm, interval_ms, burst, "per-IP rate limiting enabled");
        Arc::new(limiter)
    })
}

/// Serialize reloads without making Tokio shutdown wait for a stalled filesystem.
#[cfg(unix)]
async fn read_limits(
    path: std::path::PathBuf,
    active: Arc<RuntimeLimits>,
    overrides: LimitOverrides,
) -> anyhow::Result<RuntimeLimits> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new().spawn(move || {
        // Shutdown may drop the receiver. The reader never owns live server state.
        let loaded = super::super::config::load_reload_config(&path, &active, overrides);
        drop(tx.send(loaded));
    })?;
    rx.await.context("configuration reader stopped")?
}

#[cfg(unix)]
async fn watch_config(
    source: Option<(std::path::PathBuf, LimitOverrides)>,
    limits: Arc<arc_swap::ArcSwap<RuntimeLimits>>,
    limiter: Option<LiveLimiter>,
    shutdown: tokio_util::sync::CancellationToken,
) {
    use tokio::signal::unix::{SignalKind, signal};
    let mut hup = match signal(SignalKind::hangup()) {
        Ok(signal) => signal,
        Err(e) => return tracing::error!("Failed to register SIGHUP handler: {e}"),
    };
    while let Some(Some(())) = shutdown.run_until_cancelled(hup.recv()).await {
        let Some((path, overrides)) = &source else {
            tracing::info!("No config file specified, ignoring SIGHUP");
            continue;
        };
        let read = read_limits(path.clone(), limits.load_full(), *overrides);
        let next = match shutdown.run_until_cancelled(read).await {
            Some(Err(e)) => {
                tracing::error!("Failed to reload config on SIGHUP: {e:#}");
                continue;
            }
            Some(Ok(next)) if !shutdown.is_cancelled() => next,
            _ => return,
        };
        let old = limits.load();
        if let Some(limiter) = &limiter
            && (old.rate_limit_per_minute != next.rate_limit_per_minute
                || old.rate_limit_burst != next.rate_limit_burst)
        {
            limiter.store(configured_limiter(&next));
        }
        tracing::info!(
            path = %path.display(), idle_timeout_secs = next.idle_timeout_secs,
            rate_limit_per_minute = next.rate_limit_per_minute, "RuntimeLimits reloaded"
        );
        limits.store(Arc::new(next));
    }
}
