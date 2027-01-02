//! Signal selection and bounded drain shared by API and metrics listeners.

use super::http::AppState;
use anyhow::Result;
use tokio::sync::oneshot::{self, Receiver};
use tokio_util::task::AbortOnDropHandle;

pub(in crate::server) async fn wait_for_shutdown(shutdown: Option<Receiver<()>>) {
    if let Some(rx) = shutdown {
        if let Err(error) = rx.await {
            tracing::warn!("Shutdown sender dropped before firing: {error}");
        }
        return;
    }
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                return tokio::select! {
                    _ = ctrl_c() => (),
                    _ = sigterm.recv() => tracing::info!("Received SIGTERM, starting graceful shutdown"),
                };
            }
            Err(e) => tracing::error!("Failed to register SIGTERM handler: {e}"),
        }
    }
    ctrl_c().await;
}

async fn ctrl_c() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::error!("Failed to wait for Ctrl-C, shutting down: {error}");
    }
}

pub(super) async fn serve(
    servers: impl Future<Output = std::io::Result<((), ())>>,
    shutdown: Option<Receiver<()>>,
    state: &AppState,
    drain_secs: u64,
) -> Result<()> {
    tokio::pin!(servers);
    tokio::select! {
        result = &mut servers => return result.map(|_| ()).map_err(Into::into),
        _ = wait_for_shutdown(shutdown) => tracing::info!("Shutting down server"),
    }
    let drain = async {
        state.shutdown.cancel();
        state.close_pools();
        let jobs = async {
            if let Some(jobs) = &state.jobs {
                jobs.queue.cancel_all_queued().await;
            }
        };
        let (listeners, ()) = tokio::join!(servers, jobs);
        listeners?;
        state.tracker.close();
        state.tracker.wait().await;
        tracing::info!("Drain complete: all tracked WS/SSE/job tasks finished");
        Ok(())
    };
    let timeout = std::time::Duration::from_secs(drain_secs);
    if let Ok(result) = tokio::time::timeout(timeout, drain).await {
        return result;
    }
    tracing::warn!(
        drain_secs,
        pending = state.tracker.len(),
        "Drain window expired with tracked tasks still running or listeners still draining"
    );
    Ok(())
}

/// One subscription covers bootstrap and serving, and stops when the owner exits.
pub(super) fn subscribe(shutdown: Option<Receiver<()>>) -> (Receiver<()>, AbortOnDropHandle<()>) {
    let (tx, rx) = oneshot::channel();
    let signal = AbortOnDropHandle::new(tokio::spawn(async move {
        wait_for_shutdown(shutdown).await;
        tx.send(()).ok(); // Startup may already have failed.
    }));
    (rx, signal)
}

/// In-flight requests can finish during drain. Cancel stalled bodies only on exit.
pub(super) fn guard_requests(app: axum::Router) -> (axum::Router, tokio_util::sync::DropGuard) {
    let stop = tokio_util::sync::CancellationToken::new();
    let guard = stop.clone().drop_guard();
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
    (app, guard)
}
