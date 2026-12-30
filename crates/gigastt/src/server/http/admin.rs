//! Administrative endpoints (model hot-reload).

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::Deserialize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use super::error::{api_error, api_pool_closed_error};
use super::state::AppState;

/// Keep model reload local even with `--bind-all` or `--cors-allow-any`.
pub(super) fn peer_is_loopback(peer: &std::net::SocketAddr) -> bool {
    peer.ip().is_loopback()
}

/// Query parameters for `POST /v1/admin/reload`.
#[derive(Debug, Default, Deserialize)]
pub struct ReloadQuery {
    /// Soft reload: swap the new engine in **before** warmup, then wait (up to
    /// a few seconds) for the previous engine's in-flight holders to release
    /// so warmup does not stack on a still-resident old engine. Peak during
    /// the build phase can still approach ~2× ready; soft targets the
    /// warm+old double stack on edge hosts.
    #[serde(default)]
    pub soft: bool,
}

type ReloadGuard = Arc<tokio::sync::OwnedMutexGuard<()>>;

// A dropped HTTP handler cannot cancel native work. Hold the lock in both
// places so no second build can overlap a build, soft drain or warmup.
async fn blocking<T: Send + 'static>(
    guard: &ReloadGuard,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, tokio::task::JoinError> {
    let guard = guard.clone();
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        work()
    })
    .await
}

/// POST /v1/admin/reload — rebuild the inference engine from the boot recipe and
/// atomically swap it in without a restart.
///
/// Strictly loopback-only (checked here, not just via the origin middleware),
/// serialized by a mutex so two reloads can't race, and fail-safe: a build error
/// leaves the currently-serving engine untouched.
///
/// Order is **build → swap → warm** (not warm-before-swap): once the swap
/// completes, the previous engine can drop as soon as in-flight work finishes,
/// so the warm peak is not forced to stack on a still-serving old copy.
/// `?soft=true` waits briefly for that drop before warming.
///
/// In-flight requests keep the engine they started on and finish against its
/// pool; the old engine drops when its last reference goes.
pub async fn reload(
    axum::extract::ConnectInfo(peer): axum::extract::ConnectInfo<std::net::SocketAddr>,
    Query(query): Query<ReloadQuery>,
    State(state): State<Arc<AppState>>,
) -> Response {
    if !peer_is_loopback(&peer) {
        tracing::warn!(peer = %peer, "Rejecting non-loopback model reload request");
        return api_error(
            StatusCode::FORBIDDEN,
            "Model reload is only available from loopback",
            "loopback_only",
        )
        .into_response();
    }

    let Some(builder) = state.engine_builder.clone() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Model reload is not available on this server",
            "reload_unsupported",
        )
        .into_response();
    };

    if state.shutdown.is_cancelled() {
        return api_pool_closed_error().into_response();
    }
    let Ok(guard) = state.reload_lock.clone().try_lock_owned() else {
        return api_error(
            StatusCode::CONFLICT,
            "A model reload is already in progress",
            "reload_in_progress",
        )
        .into_response();
    };

    let guard = Arc::new(guard);
    tracing::info!(%peer, soft = query.soft, "Rebuilding engine");

    let built = blocking(&guard, move || builder()).await;
    let new_engine = match built.unwrap_or_else(|e| Err(e.into())) {
        Ok(engine) => engine,
        Err(e) => {
            // Log details locally without exposing model paths in the response.
            tracing::error!("Model reload build failed: {e:#}");
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Model reload failed; the previous model is still serving",
                "reload_failed",
            )
            .into_response();
        }
    };

    let variant = new_engine.variant();
    let encoder = if new_engine.is_int8() { "int8" } else { "fp32" };

    let live = Arc::new(new_engine);
    let Some(previous) = state.publish(&live) else {
        return api_pool_closed_error().into_response();
    };
    tracing::info!(
        variant = variant.as_str(),
        encoder,
        soft = query.soft,
        "Model reloaded and swapped (warmup next)"
    );

    let timeout = query.soft.then_some(Duration::from_secs(5));
    let shutdown = state.shutdown.clone();
    let soft_drained = drain_previous(previous, timeout, &guard, shutdown.clone()).await;
    if let Err(join_err) = blocking(&guard, move || {
        if !shutdown.is_cancelled()
            && let Err(e) = live.warmup()
        {
            tracing::warn!("Reloaded engine warmup failed (already serving): {e:#}");
        }
    })
    .await
    {
        tracing::error!("Model reload warmup task panicked: {join_err}");
        // Engine is already swapped and serving; still report success.
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "reloaded": true,
            "variant": variant.as_str(),
            "encoder": encoder,
            "soft": query.soft,
            "soft_drained": soft_drained,
        })),
    )
        .into_response()
}

async fn drain_previous<T: Send + Sync + 'static>(
    previous: Arc<T>,
    timeout: Option<Duration>,
    guard: &ReloadGuard,
    shutdown: CancellationToken,
) -> bool {
    blocking(guard, move || {
        let Some(timeout) = timeout else { return true };
        let start = Instant::now();
        while Arc::strong_count(&previous) > 1 {
            if shutdown.is_cancelled() {
                return false;
            }
            if start.elapsed() >= timeout {
                let holders = Arc::strong_count(&previous);
                tracing::warn!(
                    holders,
                    ?timeout,
                    "Previous engine still held; warming anyway"
                );
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        true
    })
    .await
    .unwrap_or_else(|err| {
        tracing::error!(%err, ?timeout, "Previous engine release task failed; warming anyway");
        timeout.is_none()
    })
}

#[cfg(test)]
mod tests;
