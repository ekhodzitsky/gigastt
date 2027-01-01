//! Warm the engine and bind both listeners before starting background work.
use super::{
    Engine, LOG_TARGET, Receiver, ServerConfig, SocketAddr, TcpListener, http, reload, shutdown,
};
use crate::server::{jobs, metrics, router};
use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use axum::{Router, routing::get};
use std::sync::Arc;

impl reload::ConfiguredServer {
    pub(super) async fn serve(
        mut self,
        engine: Engine,
        listener: TcpListener,
        signal: Option<Receiver<()>>,
    ) -> Result<()> {
        let config = &mut self.config;
        let startup = self.startup;
        let zero_context = startup.jobs_file_zero_context;
        let engine = prepare_engine(engine, config, zero_context).await?;
        let addr = listener.local_addr()?;
        let (metrics_listener, metrics_registry) = bind_metrics(config).await?.unzip();
        warn_session_cap(&config.limits);
        let mut state = http::AppState {
            engine: Arc::new(ArcSwap::from_pointee(engine)),
            engine_builder: reload::checked_builder(startup.engine_builder, zero_context),
            reload_lock: Default::default(),
            limits: Arc::new(ArcSwap::from_pointee(config.limits.clone())),
            metrics_registry,
            shutdown: Default::default(),
            tracker: Default::default(),
            jobs: None,
        };
        // A failed listener or a dropped server future must stop detached workers.
        let _cancel_on_exit = state.shutdown.clone().drop_guard();
        state.jobs = start_jobs(&state, config.batch_pool_size, zero_context);
        let state = Arc::new(state);
        let limiter = reload::start(config, &state, startup.overrides);
        let app = router::application(config, state.clone(), limiter);
        log_endpoints(config, addr);
        let (app, _stop_on_exit) = shutdown::guard_requests(app);
        let servers = serve_both(listener, app, metrics_listener, &state);
        let drain_secs = config.limits.shutdown_drain_secs.max(1);
        shutdown::serve(servers, signal, &state, drain_secs).await
    }
}

async fn prepare_engine(
    mut engine: Engine,
    config: &mut ServerConfig,
    zero_context: bool,
) -> Result<Engine> {
    if zero_context {
        engine = reload::check_job_context(engine)?;
        tracing::info!(target: LOG_TARGET, "Experimental file zero context enabled for asynchronous jobs");
    }
    config.limits.normalize_pool_checkout_timeout();
    // Warmup is best effort after provider fallback has been resolved.
    tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        match engine.warmup() {
            Ok(()) => tracing::info!(target: LOG_TARGET,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "Engine warmup complete"
            ),
            Err(e) => {
                tracing::warn!(target: LOG_TARGET, "Engine warmup failed (serving anyway): {e:#}")
            }
        }
        engine
    })
    .await
    .context("engine warmup task panicked")
}

async fn bind_metrics(
    config: &ServerConfig,
) -> Result<Option<(TcpListener, Arc<metrics::MetricsRegistry>)>> {
    if !config.metrics_enabled {
        return Ok(None);
    }
    let target = config.metrics_listen;
    let listener = TcpListener::bind(target)
        .await
        .with_context(|| format!("Failed to bind metrics listener on {target}"))?;
    let registry = Arc::new(metrics::register_server_metrics());
    let bound = listener.local_addr()?;
    tracing::info!(target: LOG_TARGET, "  Metrics:   http://{bound}/metrics");
    Ok(Some((listener, registry)))
}

fn warn_session_cap(limits: &crate::server::RuntimeLimits) {
    // A shorter session cap overrides the idle timeout. Allow it but warn.
    if limits.max_session_secs != 0 && limits.max_session_secs < limits.idle_timeout_secs {
        tracing::warn!(target: LOG_TARGET,
            max_session_secs = limits.max_session_secs,
            idle_timeout_secs = limits.idle_timeout_secs,
            "max_session_secs < idle_timeout_secs — sessions will be capped before \
             the idle timer can fire; this is probably not what you want"
        );
    }
}

pub(in crate::server) fn job_workers(engine: &Engine, requested: usize) -> usize {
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
    tracing::info!(target: LOG_TARGET, concurrency, max_retries, "/v1/jobs enabled");
    Some(http::JobServerState { store, queue })
}

fn log_endpoints(config: &ServerConfig, addr: SocketAddr) {
    tracing::info!(target: LOG_TARGET, "gigastt server listening on http://{addr}");
    tracing::info!(target: LOG_TARGET, "  WebSocket: ws://{addr}/v1/ws");
    tracing::info!(target: LOG_TARGET,
        "  REST API:  http://{addr}/health, /ready, /v1/transcribe, /v1/transcribe/stream, /v1/audio/transcriptions"
    );
    if config.origin_policy.allow_any {
        tracing::warn!(target: LOG_TARGET,
            "CORS allow-any is ON: any cross-origin page can call this server. \
             Only use with trusted callers."
        );
    } else if !config.origin_policy.allowed_origins.is_empty() {
        tracing::info!(target: LOG_TARGET,
            "CORS allowlist (in addition to loopback): {:?}",
            config.origin_policy.allowed_origins
        );
    }
}

async fn serve_both(
    listener: TcpListener,
    app: Router,
    metrics_listener: Option<TcpListener>,
    state: &Arc<http::AppState>,
) -> std::io::Result<((), ())> {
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
    tokio::try_join!(std::future::IntoFuture::into_future(api), metrics)
}
