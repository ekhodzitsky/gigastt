//! Bound-listener serve, drain, and SIGHUP reload loop.

use super::ServerConfig;
use super::{bootstrap, http, jobs, metrics, rate_limit, router};
use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use axum::Router;
use axum::routing::get;
use std::net::SocketAddr;
use std::sync::Arc;

fn configured_limiter(limits: &super::RuntimeLimits) -> Option<Arc<rate_limit::RateLimiter>> {
    let rpm = limits.rate_limit_per_minute;
    (rpm > 0).then(|| {
        let burst = limits.rate_limit_burst;
        let limiter = rate_limit::RateLimiter::new(rpm, burst);
        let interval_ms = limiter.interval_ms();
        tracing::info!(rpm, interval_ms, burst, "per-IP rate limiting enabled");
        Arc::new(limiter)
    })
}

/// Serialize reloads without making Tokio shutdown wait for a stalled filesystem.
#[cfg(unix)]
async fn read_limits(path: std::path::PathBuf, jobs: bool) -> Result<super::RuntimeLimits> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new().spawn(move || {
        // Shutdown may drop the receiver. The reader never owns live server state.
        let _ = tx.send(super::config::load_reload_config(&path, jobs));
    })?;
    rx.await.context("configuration reader stopped")?
}

#[cfg(unix)]
async fn watch_config(
    path: Option<std::path::PathBuf>,
    limits: Arc<ArcSwap<super::RuntimeLimits>>,
    limiter: Option<Arc<arc_swap::ArcSwapOption<rate_limit::RateLimiter>>>,
    shutdown: tokio_util::sync::CancellationToken,
) {
    use tokio::signal::unix::{SignalKind, signal};
    let mut hup = match signal(SignalKind::hangup()) {
        Ok(signal) => signal,
        Err(e) => return tracing::error!("Failed to register SIGHUP handler: {e}"),
    };
    while let Some(Some(())) = shutdown.run_until_cancelled(hup.recv()).await {
        let Some(path) = path.as_ref() else {
            tracing::info!("No config file specified, ignoring SIGHUP");
            continue;
        };
        let read = read_limits(path.clone(), limits.load().jobs_enabled);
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

/// Start server with a full [`ServerConfig`] and optional programmatic
/// shutdown signal. This is the canonical entry point — the other `run_*`
/// helpers construct a default `ServerConfig` and dispatch here.
pub async fn run_with_config(
    engine: gigastt_core::inference::Engine,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> Result<()> {
    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .context("Invalid host:port")?;
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    run_with_config_listener(engine, config, shutdown, listener).await
}

/// Share signal registration between bootstrap and direct serving. Every exit
/// returns to the caller so it can cancel workers and release its listeners.
pub(super) async fn wait_for_shutdown(shutdown: Option<tokio::sync::oneshot::Receiver<()>>) {
    match shutdown {
        Some(rx) => {
            if let Err(error) = rx.await {
                tracing::warn!("Shutdown sender dropped before firing: {error}");
            }
        }
        None => {
            #[cfg(unix)]
            let result = {
                use tokio::signal::unix::{SignalKind, signal};
                match signal(SignalKind::terminate()) {
                    Ok(mut sigterm) => {
                        tokio::select! {
                            result = tokio::signal::ctrl_c() => result,
                            _ = sigterm.recv() => {
                                tracing::info!("Received SIGTERM, starting graceful shutdown");
                                Ok(())
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to register SIGTERM handler: {e}");
                        tokio::signal::ctrl_c().await
                    }
                }
            };
            #[cfg(not(unix))]
            let result = tokio::signal::ctrl_c().await;
            if let Err(error) = result {
                tracing::error!("Failed to wait for Ctrl-C, shutting down: {error}");
            }
        }
    }
}

/// Start the server with non-blocking first-run boot.
///
/// Binds the listener immediately and serves a minimal bootstrap responder
/// (`/health` → 200 with `model: "loading"`, `/ready` → 503 `initializing`)
/// while `load` builds the engine in the background — so health probes and
/// Docker `HEALTHCHECK` never see connection-refused during the first-run model
/// download + INT8 quantization (which can take minutes). Once the engine is
/// ready the *same* bound socket is handed to [`run_with_config_listener`] with
/// no rebind / no gap. A shutdown signal that arrives before the engine finishes
/// loading aborts cleanly without ever serving real traffic.
///
/// The `load` future is expected to wrap its heavy synchronous work (quantize,
/// ONNX session load) in `spawn_blocking` so the bootstrap responder stays
/// responsive while it runs.
pub async fn run_with_config_loading<Fut>(
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    load: Fut,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<gigastt_core::inference::Engine>> + Send + 'static,
{
    run_with_config_loading_reloadable(config, shutdown, load, None).await
}

/// Like [`run_with_config_loading`], but also carries the [`http::EngineBuilder`]
/// recipe so the server that starts after the model loads exposes a working
/// `POST /v1/admin/reload`. The `load` future typically calls the *same*
/// builder once to produce the boot engine, so boot and reload share one recipe.
pub async fn run_with_config_loading_reloadable<Fut>(
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<gigastt_core::inference::Engine>> + Send + 'static,
{
    run_with_config_loading_reloadable_and_job_context(
        config,
        shutdown,
        load,
        engine_builder,
        false,
    )
    .await
}

/// Like the reloadable loading entry point, with optional zero context limited
/// to asynchronous file jobs. The previous entry point remains default-off.
pub async fn run_with_config_loading_reloadable_and_job_context<Fut>(
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
    jobs_file_zero_context: bool,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<gigastt_core::inference::Engine>> + Send + 'static,
{
    anyhow::ensure!(
        !jobs_file_zero_context || config.limits.jobs_enabled,
        "--jobs-file-zero-context requires --enable-jobs"
    );
    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .context("Invalid host:port")?;
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("gigastt bootstrapping on http://{addr} — loading model, /health is up");
    // Keep a single signal subscription across both phases, scoped to this server.
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let _signal = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
        wait_for_shutdown(shutdown).await;
        let _ = tx.send(());
    }));
    let Some(engine) = bootstrap::load_engine(&listener, load, &mut rx).await? else {
        tracing::info!("Shutdown requested during model load — exiting before serving");
        return Ok(());
    };
    tracing::info!("Model ready — starting full server");
    run_with_config_listener_and_job_context(
        engine,
        config,
        Some(rx),
        listener,
        engine_builder,
        jobs_file_zero_context,
    )
    .await
}

/// Start server with a full [`ServerConfig`], an optional shutdown signal,
/// and an already-bound TCP listener. Used by tests to eliminate the TOCTOU
/// race between `free_port()` and server startup.
pub async fn run_with_config_listener(
    engine: gigastt_core::inference::Engine,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    listener: tokio::net::TcpListener,
) -> Result<()> {
    run_with_config_listener_reloadable(engine, config, shutdown, listener, None).await
}

/// Like [`run_with_config_listener`], but also accepts the [`http::EngineBuilder`]
/// recipe that `POST /v1/admin/reload` uses to rebuild the engine in place.
/// `None` disables the reload endpoint (`reload_unsupported`) — the thin
/// `run` / `run_with_shutdown` and test entry points take that path.
pub async fn run_with_config_listener_reloadable(
    engine: gigastt_core::inference::Engine,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    listener: tokio::net::TcpListener,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()> {
    run_with_config_listener_and_job_context(
        engine,
        config,
        shutdown,
        listener,
        engine_builder,
        false,
    )
    .await
}

fn checked_job_context_builder(
    builder: Option<http::EngineBuilder>,
    enabled: bool,
) -> Option<http::EngineBuilder> {
    if !enabled {
        return builder;
    }
    builder.map(|builder| {
        let checked: http::EngineBuilder = Arc::new(move || {
            let engine = builder()?;
            engine
                .validate_file_zero_context()
                .context("--jobs-file-zero-context")?;
            Ok(engine)
        });
        checked
    })
}

pub(super) fn job_workers(engine: &gigastt_core::inference::Engine, requested: usize) -> usize {
    // A prebuilt or degraded engine may have fewer reserved slots than requested.
    let batch = engine.batch_pool.as_ref();
    batch.map_or(1, |pool| requested.max(1).min(pool.total()))
}

fn start_jobs(
    state: &http::AppState,
    batch_pool_size: usize,
    file_zero_context: bool,
) -> Option<http::JobServerState> {
    let limits = state.limits.load();
    if !limits.jobs_enabled {
        return None;
    }
    let store = Arc::new(jobs::InMemoryJobStore::new(limits.as_ref().clone()));
    let concurrency = job_workers(&state.engine.load(), batch_pool_size);
    let max_retries = limits.jobs_retry;
    let shutdown = state.shutdown.clone();
    let queue = jobs::JobQueue::new(store.clone(), concurrency, max_retries, shutdown);
    let executor = jobs::RealJobExecutor::new(
        state.engine.clone(),
        state.limits.clone(),
        state.shutdown.clone(),
    )
    .with_file_zero_context(file_zero_context);
    queue.spawn(executor, &state.tracker);
    tracing::info!(concurrency, max_retries, "/v1/jobs enabled");
    Some(http::JobServerState { store, queue })
}

async fn run_with_config_listener_and_job_context(
    engine: gigastt_core::inference::Engine,
    mut config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    listener: tokio::net::TcpListener,
    engine_builder: Option<http::EngineBuilder>,
    jobs_file_zero_context: bool,
) -> Result<()> {
    // Validate the actual resolved engine (including model auto-detection and
    // execution-provider fallback), and revalidate before any reload can swap.
    if jobs_file_zero_context {
        engine
            .validate_file_zero_context()
            .context("--jobs-file-zero-context")?;
        tracing::info!("Experimental file zero context enabled for asynchronous jobs");
    }
    let engine_builder = checked_job_context_builder(engine_builder, jobs_file_zero_context);
    config.limits.normalize_pool_checkout_timeout();

    // Warm every pooled session triplet before accepting traffic so
    // the first real request doesn't pay the EP compile / first-allocation
    // cost. Inference is blocking work — keep it off the async runtime. A
    // warmup failure is logged but not fatal: under `coreml` the engine has
    // already fallen back to the CPU EP inside `Engine::load`.
    let engine = tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        match engine.warmup() {
            Ok(()) => tracing::info!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                "Engine warmup complete"
            ),
            Err(e) => tracing::warn!("Engine warmup failed (serving anyway): {e:#}"),
        }
        engine
    })
    .await
    .context("engine warmup task panicked")?;

    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .context("Invalid host:port")?;

    // Bind both listeners before starting workers. A failed metrics bind
    // must not leave the queue or SIGHUP task holding the engine.
    let (metrics_listener, metrics_registry) = if config.metrics_enabled {
        let metrics_listener = tokio::net::TcpListener::bind(config.metrics_listen)
            .await
            .with_context(|| {
                format!(
                    "Failed to bind metrics listener on {}",
                    config.metrics_listen
                )
            })?;
        let registry = Arc::new(metrics::register_server_metrics());
        tracing::info!("Prometheus /metrics endpoint enabled");
        (Some(metrics_listener), Some(registry))
    } else {
        (None, None)
    };

    // Sanity check: an `idle_timeout` larger than `max_session_secs`
    // is usually a misconfiguration — the cap fires before the idle timeout
    // can ever apply, which is surprising. Warn without rejecting so
    // operators who intentionally want both can keep the behaviour.
    if config.limits.max_session_secs != 0
        && config.limits.max_session_secs < config.limits.idle_timeout_secs
    {
        tracing::warn!(
            max_session_secs = config.limits.max_session_secs,
            idle_timeout_secs = config.limits.idle_timeout_secs,
            "max_session_secs < idle_timeout_secs — sessions will be capped before \
             the idle timer can fire; this is probably not what you want"
        );
    }

    // Signal detached tasks on shutdown, listener failure or a dropped server future.
    let shutdown_root = tokio_util::sync::CancellationToken::new();
    let _cancel_on_exit = shutdown_root.clone().drop_guard();
    let tracker = tokio_util::task::TaskTracker::new();

    let mut state = http::AppState {
        engine: Arc::new(ArcSwap::from_pointee(engine)),
        engine_builder,
        reload_lock: Arc::new(tokio::sync::Mutex::new(())),
        limits: Arc::new(ArcSwap::from_pointee(config.limits.clone())),
        metrics_registry,
        shutdown: shutdown_root.clone(),
        tracker: tracker.clone(),
        jobs: None,
    };
    state.jobs = start_jobs(&state, config.batch_pool_size, jobs_file_zero_context);
    let state = Arc::new(state);

    // A reloadable listener needs the layer even when its initial limit is zero.
    let limiter = configured_limiter(&config.limits);
    let rate_limiter_swap = (limiter.is_some() || (cfg!(unix) && config.config_path.is_some()))
        .then(|| Arc::new(arc_swap::ArcSwapOption::from(limiter)));

    #[cfg(unix)]
    tokio::spawn(watch_config(
        config.config_path.clone(),
        state.limits.clone(),
        rate_limiter_swap.clone(),
        shutdown_root.clone(),
    ));

    if let Some(evict_limiter) = rate_limiter_swap.clone() {
        let evict_cancel = shutdown_root.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(60));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = evict_cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        if let Some(limiter) = evict_limiter.load().as_ref() {
                            limiter.evict_stale(std::time::Duration::from_secs(300));
                        }
                    }
                }
            }
        });
    }

    let app = router::application(&config, state.clone(), rate_limiter_swap);

    tracing::info!("gigastt server listening on http://{addr}");
    tracing::info!("  WebSocket: ws://{addr}/v1/ws");
    tracing::info!(
        "  REST API:  http://{addr}/health, /ready, /v1/transcribe, /v1/transcribe/stream, /v1/audio/transcriptions"
    );
    if config.origin_policy.allow_any {
        tracing::warn!(
            "CORS allow-any is ON: any cross-origin page can call this server. \
             Only use with trusted callers."
        );
    } else if !config.origin_policy.allowed_origins.is_empty() {
        tracing::info!(
            "CORS allowlist (in addition to loopback): {:?}",
            config.origin_policy.allowed_origins
        );
    }

    // Axum spawns connection tasks. Stop a stuck body reader when the owner
    // exits, but allow the request to finish throughout the drain window.
    let stop = tokio_util::sync::CancellationToken::new();
    let _stop_on_exit = stop.clone().drop_guard();
    let app = app.layer(axum::middleware::from_fn(
        move |req, next: axum::middleware::Next| {
            let stop = stop.clone();
            async move {
                stop.run_until_cancelled(next.run(req))
                    .await
                    .ok_or_else(|| {
                        let error = serde_json::json!({"error": "Server is shutting down", "code": "shutting_down"});
                        (axum::http::StatusCode::SERVICE_UNAVAILABLE, axum::Json(error))
                    })
            }
        },
    ));
    let api = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_root.clone().cancelled_owned());
    let metrics = async {
        if let Some(listener) = metrics_listener {
            let app = Router::new()
                .route("/metrics", get(http::metrics))
                .with_state(state.clone());
            tracing::info!("  Metrics:   http://{}/metrics", config.metrics_listen);
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_root.clone().cancelled_owned())
                .await?;
        }
        Ok::<_, std::io::Error>(())
    };

    // Keep both listeners scoped to this future, including on caller cancellation.
    let servers = async { tokio::try_join!(std::future::IntoFuture::into_future(api), metrics) };
    tokio::pin!(servers);
    tokio::select! {
        result = &mut servers => return result.map(|_| ()).map_err(Into::into),
        _ = wait_for_shutdown(shutdown) => tracing::info!("Shutting down server"),
    }
    let drain_secs = config.limits.shutdown_drain_secs.max(1);
    let drain = async {
        shutdown_root.cancel();
        state.close_pools();
        let jobs = async {
            if let Some(jobs) = &state.jobs {
                jobs.queue.cancel_all_queued().await;
            }
        };
        let (listeners, ()) = tokio::join!(servers, jobs);
        listeners?;
        tracker.close();
        tracker.wait().await;
        tracing::info!("Drain complete: all tracked WS/SSE/job tasks finished");
        Ok(())
    };
    match tokio::time::timeout(std::time::Duration::from_secs(drain_secs), drain).await {
        Ok(result) => result,
        Err(_) => {
            tracing::warn!(
                drain_secs,
                pending = tracker.len(),
                "Drain window expired with tracked tasks still running or listeners still draining"
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod job_context_tests {
    use super::*;

    #[tokio::test]
    async fn test_jobs_file_zero_context_startup_requires_jobs() {
        let result = run_with_config_loading_reloadable_and_job_context(
            ServerConfig::local(0),
            None,
            async { panic!("disabled jobs must reject before model load") },
            None,
            true,
        )
        .await;
        assert!(format!("{:#}", result.unwrap_err()).contains("requires --enable-jobs"));
    }

    #[test]
    fn test_jobs_file_zero_context_reload_checks_actual_engine() {
        use gigastt_core::test_support;
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_rnnt_layout(tmp.path()).unwrap();
        let dir = tmp.path().to_owned();
        let incompatible: http::EngineBuilder = Arc::new(move || {
            Ok(test_support::load_rnnt_engine(&dir, 1)?.with_file_window_concurrency(2))
        });
        assert!(checked_job_context_builder(Some(incompatible.clone()), false).unwrap()().is_ok());
        assert!(checked_job_context_builder(Some(incompatible), true).unwrap()().is_err());
        let dir = tmp.path().to_owned();
        let compatible: http::EngineBuilder =
            Arc::new(move || Ok(test_support::load_rnnt_engine(&dir, 1)?));
        assert!(checked_job_context_builder(Some(compatible), true).unwrap()().is_ok());
    }
}
