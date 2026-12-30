//! Bound-listener serve, drain, and SIGHUP reload loop.

use super::{ServerConfig, bootstrap, config::LimitOverrides, http, jobs, metrics, router};
use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use axum::Router;
use axum::routing::get;
use gigastt_core::inference::Engine;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot::Receiver;

mod reload;
mod shutdown;
pub(super) use shutdown::wait_for_shutdown;

/// Resolve localhost locally. Only numeric addresses may reach the listener.
pub(super) fn bind_address(config: &ServerConfig) -> Result<SocketAddr> {
    let host = config.host.trim();
    let port = config.port;
    if host.eq_ignore_ascii_case("localhost") {
        return Ok(SocketAddr::from((Ipv4Addr::LOCALHOST, port)));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    let literal = format!("{host}:{port}");
    literal.parse().context("Invalid host:port")
}

/// Start with the supplied [`ServerConfig`] and an optional shutdown signal.
pub async fn run_with_config(
    engine: Engine,
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
) -> Result<()> {
    let listener = TcpListener::bind(bind_address(&config)?).await?;
    run_with_config_listener(engine, config, shutdown, listener).await
}

/// Bind once and serve bootstrap probes during model loading. `/health` returns
/// 200 (loading) and `/ready` returns 503 (initializing) until the same socket
/// passes to the full server. Shutdown can cancel loading before this handoff.
/// Keep blocking model work in `spawn_blocking` so probes stay responsive.
pub async fn run_with_config_loading<Fut>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<Engine>> + Send + 'static,
{
    run_with_config_loading_reloadable(config, shutdown, load, None).await
}

/// Like [`run_with_config_loading`], but also carries the [`http::EngineBuilder`]
/// recipe so the server that starts after the model loads exposes a working
/// `POST /v1/admin/reload`. The `load` future typically calls the *same*
/// builder once to produce the boot engine, so boot and reload share one recipe.
pub async fn run_with_config_loading_reloadable<Fut>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<Engine>> + Send + 'static,
{
    ServerStartup {
        engine_builder,
        ..Default::default()
    }
    .run(config, shutdown, load)
    .await
}

/// Like the reloadable loading entry point, with optional zero context limited
/// to asynchronous file jobs. The previous entry point remains default-off.
pub async fn run_with_config_loading_reloadable_and_job_context<Fut>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
    jobs_file_zero_context: bool,
) -> Result<()>
where
    Fut: std::future::Future<Output = Result<Engine>> + Send + 'static,
{
    ServerStartup {
        engine_builder,
        jobs_file_zero_context,
        ..Default::default()
    }
    .run(config, shutdown, load)
    .await
}

/// Per-server startup policy. Older entry points supply no limit overrides.
#[derive(Default)]
pub struct ServerStartup {
    pub engine_builder: Option<http::EngineBuilder>,
    pub jobs_file_zero_context: bool,
    pub overrides: LimitOverrides,
}

impl ServerStartup {
    /// Apply explicit settings both before binding and after every TOML reload.
    pub async fn run(
        self,
        mut config: ServerConfig,
        shutdown: Option<Receiver<()>>,
        load: impl Future<Output = Result<Engine>> + Send + 'static,
    ) -> Result<()> {
        self.overrides.apply(&mut config.limits);
        config.limits.validate_rate_limit()?;
        anyhow::ensure!(
            !self.jobs_file_zero_context || config.limits.jobs_enabled,
            "--jobs-file-zero-context requires --enable-jobs"
        );
        let listener = TcpListener::bind(bind_address(&config)?).await?;
        let addr = listener.local_addr()?;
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
        run_with_config_listener_and_job_context(engine, config, Some(rx), listener, self).await
    }
}

/// Start server with a full [`ServerConfig`], an optional shutdown signal,
/// and an already-bound TCP listener. Used by tests to eliminate the TOCTOU
/// race between `free_port()` and server startup.
pub async fn run_with_config_listener(
    engine: Engine,
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    listener: TcpListener,
) -> Result<()> {
    run_with_config_listener_reloadable(engine, config, shutdown, listener, None).await
}

/// Like [`run_with_config_listener`], but also accepts the [`http::EngineBuilder`]
/// recipe that `POST /v1/admin/reload` uses to rebuild the engine in place.
/// `None` disables the reload endpoint (`reload_unsupported`) — the thin
/// `run` / `run_with_shutdown` and test entry points take that path.
pub async fn run_with_config_listener_reloadable(
    engine: Engine,
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    listener: TcpListener,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()> {
    config.limits.validate_rate_limit()?;
    let startup = ServerStartup {
        engine_builder,
        ..Default::default()
    };
    run_with_config_listener_and_job_context(engine, config, shutdown, listener, startup).await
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

pub(super) fn job_workers(engine: &Engine, requested: usize) -> usize {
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
    let mut queue = jobs::JobQueue::unshared(store.clone(), concurrency, max_retries, shutdown);
    queue.file_zero_context = file_zero_context;
    let queue = Arc::new(queue);
    let engine = state.engine.clone();
    let executor = jobs::RealJobExecutor::new(engine, state.limits.clone(), state.shutdown.clone())
        .with_file_zero_context(queue.file_zero_context);
    queue.spawn(executor, &state.tracker);
    tracing::info!(concurrency, max_retries, "/v1/jobs enabled");
    Some(http::JobServerState { store, queue })
}

async fn run_with_config_listener_and_job_context(
    engine: Engine,
    mut config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    listener: TcpListener,
    startup: ServerStartup,
) -> Result<()> {
    let jobs_file_zero_context = startup.jobs_file_zero_context;
    // Validate the resolved engine here and again before each reload.
    if jobs_file_zero_context {
        engine
            .validate_file_zero_context()
            .context("--jobs-file-zero-context")?;
        tracing::info!("Experimental file zero context enabled for asynchronous jobs");
    }
    config.limits.normalize_pool_checkout_timeout();

    // Warm pooled sessions off the reactor before accepting traffic.
    // Loading has already resolved provider fallback, so warmup is best effort.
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

    let addr = listener.local_addr()?;

    // Bind before workers start so a failed metrics bind cannot retain the engine.
    let (metrics_listener, metrics_registry) = if config.metrics_enabled {
        let target = config.metrics_listen;
        let metrics_listener = TcpListener::bind(target)
            .await
            .with_context(|| format!("Failed to bind metrics listener on {target}"))?;
        let registry = Arc::new(metrics::register_server_metrics());
        let bound = metrics_listener.local_addr()?;
        tracing::info!("  Metrics:   http://{bound}/metrics");
        (Some(metrics_listener), Some(registry))
    } else {
        (None, None)
    };

    // A shorter session cap overrides the idle timeout. Allow it but warn.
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

    let mut state = http::AppState {
        engine: Arc::new(ArcSwap::from_pointee(engine)),
        engine_builder: checked_job_context_builder(startup.engine_builder, jobs_file_zero_context),
        reload_lock: Arc::new(tokio::sync::Mutex::new(())),
        limits: Arc::new(ArcSwap::from_pointee(config.limits.clone())),
        metrics_registry,
        shutdown: tokio_util::sync::CancellationToken::new(),
        tracker: tokio_util::task::TaskTracker::new(),
        jobs: None,
    };
    // Stop detached tasks on listener failure or a dropped server future.
    let _cancel_on_exit = state.shutdown.clone().drop_guard();
    state.jobs = start_jobs(&state, config.batch_pool_size, jobs_file_zero_context);
    let state = Arc::new(state);

    let limiter = reload::start(&config, &state, startup.overrides);
    let app = router::application(&config, state.clone(), limiter);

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
    .with_graceful_shutdown(state.shutdown.clone().cancelled_owned());
    let metrics = async {
        if let Some(listener) = metrics_listener {
            let app = Router::new()
                .route("/metrics", get(http::metrics))
                .with_state(state.clone());
            axum::serve(listener, app)
                .with_graceful_shutdown(state.shutdown.clone().cancelled_owned())
                .await?;
        }
        Ok::<_, std::io::Error>(())
    };

    // Keep both listeners scoped to this future, including on caller cancellation.
    let servers = async { tokio::try_join!(std::future::IntoFuture::into_future(api), metrics) };
    let drain_secs = config.limits.shutdown_drain_secs.max(1);
    shutdown::serve(servers, shutdown, &state, drain_secs).await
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
