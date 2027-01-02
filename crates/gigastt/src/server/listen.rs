//! Public server entry points and handoff from bootstrap to the main listener.
use super::{ServerConfig, bootstrap, config::LimitOverrides, http};
use anyhow::{Context, Result};
use gigastt_core::inference::Engine;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use tokio::{net::TcpListener, sync::oneshot::Receiver};

mod reload;
mod shutdown;
mod startup;
#[cfg(v4_inference)]
pub(super) use shutdown::wait_for_shutdown;
#[cfg(test)]
pub(super) use startup::job_workers;

const LOG_TARGET: &str = module_path!();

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

/// Bind once and keep /health and /ready available while the engine loads.
/// Use spawn_blocking for model work so probes and shutdown stay responsive.
pub async fn run_with_config_loading<Fut: Future<Output = Result<Engine>> + Send + 'static>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
) -> Result<()> {
    run_with_config_loading_reloadable(config, shutdown, load, None).await
}

/// Supply the recipe for `POST /v1/admin/reload` alongside the initial load.
pub async fn run_with_config_loading_reloadable<
    Fut: Future<Output = Result<Engine>> + Send + 'static,
>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()> {
    ServerStartup::reloadable(engine_builder, false)
        .run(config, shutdown, load)
        .await
}

/// Like the reloadable loading entry point, with optional zero context limited
/// to asynchronous file jobs. The previous entry point remains default-off.
pub async fn run_with_config_loading_reloadable_and_job_context<
    Fut: Future<Output = Result<Engine>> + Send + 'static,
>(
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    load: Fut,
    engine_builder: Option<http::EngineBuilder>,
    jobs_file_zero_context: bool,
) -> Result<()> {
    ServerStartup::reloadable(engine_builder, jobs_file_zero_context)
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
    fn reloadable(
        engine_builder: Option<http::EngineBuilder>,
        jobs_file_zero_context: bool,
    ) -> Self {
        Self {
            engine_builder,
            jobs_file_zero_context,
            ..Self::default()
        }
    }

    /// Apply explicit settings both before binding and after every TOML reload.
    pub async fn run(
        self,
        config: ServerConfig,
        shutdown: Option<Receiver<()>>,
        load: impl Future<Output = Result<Engine>> + Send + 'static,
    ) -> Result<()> {
        let server = self.configure(config)?;
        let listener = TcpListener::bind(bind_address(&server.config)?).await?;
        let addr = listener.local_addr()?;
        tracing::info!("gigastt bootstrapping on http://{addr} — loading model, /health is up");
        let (mut rx, _signal) = shutdown::subscribe(shutdown);
        let Some(engine) = bootstrap::load_engine(&listener, load, &mut rx).await? else {
            tracing::info!("Shutdown requested during model load — exiting before serving");
            return Ok(());
        };
        tracing::info!("Model ready — starting full server");
        server.serve(engine, listener, Some(rx)).await
    }
}

/// Serve a preloaded engine on an already-bound socket.
pub async fn run_with_config_listener(
    engine: Engine,
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    listener: TcpListener,
) -> Result<()> {
    run_with_config_listener_reloadable(engine, config, shutdown, listener, None).await
}

/// Enable engine reload on a bound socket when a builder is supplied.
pub async fn run_with_config_listener_reloadable(
    engine: Engine,
    config: ServerConfig,
    shutdown: Option<Receiver<()>>,
    listener: TcpListener,
    engine_builder: Option<http::EngineBuilder>,
) -> Result<()> {
    ServerStartup::reloadable(engine_builder, false)
        .configure(config)?
        .serve(engine, listener, shutdown)
        .await
}

#[cfg(test)]
#[path = "listen/tests.rs"]
mod job_context_tests;
