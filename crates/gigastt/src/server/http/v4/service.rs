//! Start both listeners atomically and drain native work on shutdown.
use super::{FileProfile, FileRunner, FileState, router, style_name};
use crate::server::{
    RuntimeLimits, ServerConfig,
    http::state::JobServerState,
    jobs::{InMemoryJobStore, JobQueue, JobStore},
    metrics::{self, MetricsRegistry},
    ws::native_v4::{NativeRuntime, NativeState, NativeV4Streaming},
};
use anyhow::{Context, Result, ensure};
use axum::{Router, extract::State, response::Response, routing::get};
use std::{net::SocketAddr, sync::Arc, time::Duration};
use tokio::{
    net::TcpListener,
    sync::{Semaphore, oneshot},
};
use tokio_util::{
    sync::CancellationToken,
    task::{AbortOnDropHandle, TaskTracker},
};

struct MetricsListener {
    socket: TcpListener,
    registry: Arc<MetricsRegistry>,
}

type MetricsTask = AbortOnDropHandle<std::io::Result<()>>;

impl MetricsListener {
    async fn bind(config: &ServerConfig, streaming: bool) -> Result<Option<Self>> {
        if !config.metrics_enabled {
            return Ok(None);
        }
        let target = config.metrics_listen;
        let socket = TcpListener::bind(target)
            .await
            .with_context(|| format!("Failed to bind metrics listener on {target}"))?;
        let bound = socket.local_addr()?;
        tracing::info!("Prometheus metrics: http://{bound}/metrics");
        let registry = metrics::register_http_metrics();
        if streaming {
            metrics::register_ws_metrics(&registry);
            registry.gauge_set(metrics::WS_ACTIVE_CONNECTIONS, &[], 0);
        }
        Ok(Some(Self {
            socket,
            registry: Arc::new(registry),
        }))
    }

    fn start(self, cancel: CancellationToken) -> MetricsTask {
        async fn scrape(State(registry): State<Arc<MetricsRegistry>>) -> Response {
            metrics::prometheus_response(&registry)
        }
        let app = Router::new()
            .route("/metrics", get(scrape))
            .with_state(self.registry);
        AbortOnDropHandle::new(tokio::spawn(async move {
            axum::serve(self.socket, app)
                .with_graceful_shutdown(cancel.cancelled_owned())
                .await
        }))
    }
}

impl FileProfile {
    fn validate(&self, config: &ServerConfig, streaming: Option<&NativeV4Streaming>) -> Result<()> {
        let ceiling = self.family.audio_ceiling();
        ensure!(
            config.config_path.is_none()
                && config.batch_pool_size == 0
                && config.limits.max_audio_secs <= ceiling,
            "v4 requires an audio limit no greater than {ceiling} seconds, without config reload or a separate batch pool"
        );
        ensure!(
            !config.metrics_enabled || config.metrics_listen.ip().is_loopback(),
            "v4 metrics listener requires a loopback address"
        );
        if let Some(stream) = streaming {
            ensure!(
                stream.family() == self.family.name() && stream.head() == self.family.head(),
                "native streaming pack family and head must match the file profile"
            );
        }
        Ok(())
    }

    pub(super) async fn serve(
        self,
        mut config: ServerConfig,
        streaming: Option<NativeV4Streaming>,
        shutdown: Option<oneshot::Receiver<()>>,
    ) -> Result<()> {
        self.validate(&config, streaming.as_ref())?;
        config.limits.normalize_pool_checkout_timeout();
        // Do not start a queue or accept traffic until both binds have succeeded.
        let listener = TcpListener::bind(crate::server::listen::bind_address(&config)?).await?;
        let addr = listener.local_addr()?;
        let metrics = MetricsListener::bind(&config, streaming.is_some()).await?;
        let registry = metrics.as_ref().map(|m| m.registry.clone());
        let runner = FileRunner::new(self, config.limits.clone());
        let _shutdown_guard = runner.shutdown.clone().drop_guard();
        let state = Arc::new(FileState::new(runner, streaming, registry.clone()));
        let app = router::app(state.clone(), config, registry);
        let metrics_server = metrics.map(|m| m.start(state.runner.shutdown.clone()));
        tracing::info!(
            "gigastt v4 server listening on http://{addr}, file style {}, native WebSocket {}",
            style_name(state.runner.style),
            state.native_ws.is_some()
        );
        let stop = state.clone();
        let result = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async move { stop.stop_on_signal(shutdown).await })
        .await;
        state.runner.drain(metrics_server).await?;
        Ok(result?)
    }
}

impl FileRunner {
    fn new(profile: FileProfile, limits: RuntimeLimits) -> Self {
        let job_store = limits
            .jobs_enabled
            .then(|| Arc::new(InMemoryJobStore::new(limits.clone())));
        Self {
            decode: profile.decode,
            style: profile.style,
            family: profile.family,
            job_store,
            slot: Arc::new(Semaphore::new(1)),
            limits: Arc::new(limits),
            shutdown: CancellationToken::new(),
            tracker: TaskTracker::new(),
        }
    }

    fn start_jobs(&self) -> Option<JobServerState> {
        let store: Arc<dyn JobStore> = self.job_store.as_ref()?.clone();
        let queue = JobQueue::new(store.clone(), 1, 0, self.shutdown.clone());
        queue.spawn(self.clone(), &self.tracker);
        Some(JobServerState { store, queue })
    }

    async fn drain(&self, metrics_server: Option<MetricsTask>) -> Result<()> {
        self.shutdown.cancel();
        self.tracker.close();
        let drain = Duration::from_secs(self.limits.shutdown_drain_secs.max(1));
        if tokio::time::timeout(drain, self.tracker.wait())
            .await
            .is_err()
        {
            tracing::warn!("v4 file server drain timeout; native work may still be finishing");
        }
        if let Some(mut handle) = metrics_server {
            match tokio::time::timeout(drain, &mut handle).await {
                Ok(result) => result??,
                Err(_) => {
                    tracing::warn!("v4 metrics listener drain timeout");
                    handle.abort();
                    drop(handle.await); // Join the aborted listener after the timeout.
                }
            }
        }
        Ok(())
    }
}

impl FileState {
    fn new(
        runner: FileRunner,
        streaming: Option<NativeV4Streaming>,
        registry: Option<Arc<MetricsRegistry>>,
    ) -> Self {
        let jobs = runner.start_jobs();
        let native_ws = streaming.map(|pack| {
            Arc::new(NativeState::new(
                pack,
                runner.style,
                NativeRuntime {
                    limits: runner.limits.clone(),
                    shutdown: runner.shutdown.clone(),
                    tracker: runner.tracker.clone(),
                    metrics_registry: registry,
                },
            ))
        });
        Self {
            runner,
            jobs,
            native_ws,
        }
    }

    async fn stop_on_signal(&self, shutdown: Option<oneshot::Receiver<()>>) {
        crate::server::listen::wait_for_shutdown(shutdown).await;
        self.runner.shutdown.cancel();
        self.runner.slot.close();
        if let Some(jobs) = &self.jobs {
            jobs.queue.cancel_all_queued().await;
        }
    }
}
