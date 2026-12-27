//! File-profile routes and the order of request admission and accounting.
use super::{FileState, handlers, jobs};
use crate::server::{
    ServerConfig, config, metrics::MetricsRegistry, middleware, rate_limit, upload::UploadAdmission,
};
use axum::{
    Router,
    extract::DefaultBodyLimit,
    http::StatusCode,
    middleware::{from_fn, from_fn_with_state},
    routing::{get, post},
};
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

type Routes = Router<Arc<FileState>>;

async fn preflight() -> StatusCode {
    StatusCode::NO_CONTENT
}

fn protected_routes(state: &FileState) -> Routes {
    let mut routes = Router::new()
        .route("/v1/models", get(handlers::models).options(preflight))
        .route(
            "/v1/admin/reload",
            post(handlers::reload_unsupported).options(preflight),
        );
    let ws = if state.native_ws.is_some() {
        get(handlers::native_websocket)
    } else {
        get(handlers::ws_unsupported)
    };
    routes = routes.route("/v1/ws", ws.options(preflight));
    let live = state.runner.decode.is_none();
    for (path, handler) in [
        ("/v1/transcribe", post(handlers::transcribe)),
        ("/v1/transcribe/stream", post(handlers::stream)),
        ("/v1/audio/transcriptions", post(handlers::openai)),
    ] {
        let endpoint = if live {
            post(handlers::file_disabled)
        } else {
            handler
        };
        routes = routes.route(path, endpoint.options(preflight));
    }
    if live {
        return routes.route("/v1/jobs", post(handlers::file_disabled).options(preflight));
    }
    match state.jobs {
        Some(_) => with_jobs(routes),
        None => routes,
    }
}

fn with_jobs(routes: Routes) -> Routes {
    routes
        .route("/v1/jobs", post(jobs::submit_job).options(preflight))
        .route(
            "/v1/jobs/{id}",
            get(jobs::job_status)
                .delete(jobs::job_cancel)
                .options(preflight),
        )
        .route(
            "/v1/jobs/{id}/result",
            get(jobs::job_result).options(preflight),
        )
        .route("/v1/jobs/{id}/events", get(jobs::job_events))
}

async fn evict_idle(limiter: Arc<rate_limit::RateLimiter>, shutdown: CancellationToken) {
    loop {
        tokio::select! {
            _ = shutdown.cancelled() => break,
            _ = tokio::time::sleep(Duration::from_secs(60)) => {
                limiter.evict_stale(Duration::from_secs(300));
            }
        }
    }
}

fn protected(
    state: &FileState,
    config: &ServerConfig,
    metrics: Option<Arc<MetricsRegistry>>,
) -> Routes {
    let limits = &config.limits;
    let admission = UploadAdmission::new(1, config::pool_retry_after_secs(limits));
    let routes = protected_routes(state)
        .route_layer(from_fn_with_state(admission, crate::server::upload::admit));
    if limits.rate_limit_per_minute == 0 {
        return routes;
    }
    let limiter = Arc::new(rate_limit::RateLimiter::new(
        limits.rate_limit_per_minute,
        limits.rate_limit_burst,
    ));
    tokio::spawn(evict_idle(limiter.clone(), state.runner.shutdown.clone()));
    let trust = config.trust_proxy;
    routes.layer(from_fn(move |req, next| {
        rate_limit::rate_limit_middleware(limiter.clone(), trust, metrics.clone(), req, next)
    }))
}

pub(super) fn app(
    state: Arc<FileState>,
    config: ServerConfig,
    metrics: Option<Arc<MetricsRegistry>>,
) -> Router {
    let protected = protected(&state, &config, metrics.clone());
    let policy = Arc::new(config.origin_policy);
    let app = Router::new()
        .route("/health", get(handlers::health))
        .route("/ready", get(handlers::ready))
        .merge(protected)
        .layer(DefaultBodyLimit::max(config.limits.body_limit_bytes))
        .layer(from_fn(move |req, next| {
            middleware::origin_middleware(policy.clone(), req, next)
        }))
        .layer(from_fn(middleware::request_id_middleware))
        .with_state(state);
    // Outer accounting must include rejected requests.
    match metrics {
        Some(registry) => app.layer(from_fn_with_state(
            registry,
            middleware::http_request_metrics,
        )),
        None => app,
    }
}
