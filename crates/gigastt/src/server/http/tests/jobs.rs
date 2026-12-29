//! Job HTTP handlers — model-free via the mock engine + in-memory store.

use super::*;
use crate::server::http::{
    JobServerState, cancel_job, get_job, get_job_result, job_events, submit_job,
};
use crate::server::jobs::{InMemoryJobStore, Job, JobQueue, JobStatus, JobStore};
use axum::extract::Path;
use axum::response::IntoResponse;

fn jobs_state(engine: Arc<Engine>, limits: RuntimeLimits) -> Arc<AppState> {
    let store: Arc<dyn crate::server::jobs::JobStore> =
        Arc::new(InMemoryJobStore::new(limits.clone()));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let queue = JobQueue::new(store.clone(), 1, 0, shutdown.clone());
    Arc::new(AppState {
        engine: engine_swap(engine),
        limits: Arc::new(ArcSwap::from_pointee(limits)),
        metrics_registry: None,
        engine_builder: None,
        reload_lock: Arc::new(tokio::sync::Mutex::new(())),
        shutdown,
        tracker: tokio_util::task::TaskTracker::new(),
        jobs: Some(JobServerState { store, queue }),
    })
}

#[tokio::test]
async fn test_submit_job_disabled_is_404() {
    let mut state = jobs_state(test_engine(), RuntimeLimits::default());
    Arc::get_mut(&mut state).unwrap().jobs = None;
    let err = submit_job(State(state), Query(ExportParams::default()), short_wav())
        .await
        .expect_err("jobs disabled");
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_invalid_job_options_never_enqueue_or_mask_earlier_errors() {
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    let conflict = "channels=split&diarization=true";
    for (query, body, code) in [
        ("", Bytes::new(), "empty_body"),
        ("format=bogus", Bytes::new(), "empty_body"),
        ("codec=bogus", Bytes::new(), "empty_body"),
        (conflict, short_wav(), "conflicting_modes"),
        (
            &format!("{conflict}&format=bogus"),
            short_wav(),
            "conflicting_modes",
        ),
        (
            &format!("{conflict}&codec=bogus"),
            short_wav(),
            "conflicting_modes",
        ),
        ("codec=bad&format=bogus", short_wav(), "unsupported_codec"),
        ("codec=pcmu", short_wav(), "invalid_sample_rate"),
        (
            "codec=g722&sample_rate=44100",
            short_wav(),
            "invalid_sample_rate",
        ),
        ("format=bogus", short_wav(), "invalid_format"),
    ] {
        let error = submit_job(State(state.clone()), job_query(query), body)
            .await
            .unwrap_err();
        assert_eq!(error.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(error.into_body(), 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["code"], code);
    }
    let store = &state.jobs.as_ref().unwrap().store;
    assert_eq!(store.next_queued().await.unwrap(), None);
}

fn job_query(query: &str) -> Query<ExportParams> {
    Query::try_from_uri(&format!("/v1/jobs?{query}").parse().unwrap()).unwrap()
}

#[tokio::test]
async fn test_submit_job_payload_too_large() {
    let state = jobs_state(
        test_engine(),
        RuntimeLimits {
            body_limit_bytes: 4,
            ..RuntimeLimits::default()
        },
    );
    let err = submit_job(State(state), Query(ExportParams::default()), short_wav())
        .await
        .expect_err("too large");
    assert_eq!(err.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn test_submit_job_accepts_export_formats_and_aliases() {
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    for name in [
        "json", "JSON", "txt", "text", "srt", "vtt", "md", "markdown",
    ] {
        let query = job_query(&format!("format={name}"));
        let resp = submit_job(State(state.clone()), query, short_wav())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED, "{name}");
    }
}

#[tokio::test]
async fn test_submit_get_cancel_job_round_trip() {
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    let resp = submit_job(
        State(state.clone()),
        Query(ExportParams::default()),
        short_wav(),
    )
    .await
    .expect("submit");
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let id = v["job_id"].as_str().unwrap().to_string();

    let resp = get_job(State(state.clone()), Path(id.clone()))
        .await
        .expect("get");
    assert_eq!(resp.status(), StatusCode::OK);

    let err = get_job_result(State(state.clone()), Path(id.clone()))
        .await
        .expect_err("not finished");
    assert_eq!(err.status(), StatusCode::CONFLICT);

    let resp = cancel_job(State(state.clone()), Path(id.clone()))
        .await
        .expect("cancel");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);

    let err = get_job(State(state.clone()), Path("missing".into()))
        .await
        .expect_err("missing");
    assert_eq!(err.status(), StatusCode::NOT_FOUND);

    let events = job_events(State(state), Path(id)).await.expect("events");
    drop(events);
}

#[tokio::test]
async fn test_get_job_result_returns_json_when_done() {
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    let store = &state.jobs.as_ref().unwrap().store;
    let mut job = Job::queued(short_wav(), ExportParams::default());
    job.status = JobStatus::Done;
    job.result = Some(sample_export_result());
    let id = store.create(job).await.expect("create");

    let resp = get_job_result(State(state), Path(id))
        .await
        .expect("result");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 16)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["text"], "привет мир");
}

#[tokio::test]
async fn test_submit_job_capacity_returns_retryable_backpressure() {
    let state = jobs_state(
        test_engine(),
        RuntimeLimits {
            jobs_max: 1,
            ..RuntimeLimits::default()
        },
    );
    let submit = |query| submit_job(State(state.clone()), job_query(query), short_wav());
    submit("").await.unwrap();
    for query in ["", "format=bogus", "codec=bogus"] {
        let error = submit(query).await.unwrap_err();
        assert_queue_full(error).await;
    }
}

async fn assert_queue_full(error: crate::server::http::error::ApiError) {
    let response = error.into_response();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(response.headers().contains_key(header::RETRY_AFTER));
    let bytes = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["code"], "queue_full");
    assert!(json["retry_after_ms"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn test_cancel_completed_job_preserves_terminal_event() {
    use crate::server::jobs::{JobEvent, JobTransition};
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    let store = &state.jobs.as_ref().unwrap().store;
    let id = store
        .create(Job::queued(short_wav(), ExportParams::default()))
        .await
        .unwrap();
    store.transition(&id, JobTransition::Start).await.unwrap();
    let (tx, mut rx) = crate::server::jobs::job_event_channel();
    store.subscribe(&id, tx).await.unwrap();
    store
        .transition(&id, JobTransition::Complete(sample_export_result()))
        .await
        .unwrap();
    let error = cancel_job(State(state.clone()), Path(id.clone()))
        .await
        .unwrap_err();
    assert_eq!(error.status(), StatusCode::CONFLICT);
    assert_eq!(
        store.get(&id).await.unwrap().unwrap().status,
        JobStatus::Done
    );
    assert!(matches!(rx.try_recv(), Ok(JobEvent::Done)));
    assert!(matches!(
        rx.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
    ));
}

struct AdmissionStore {
    inner: InMemoryJobStore,
    advisory_full: bool,
}

impl JobStore for AdmissionStore {
    fn create<'a>(
        &'a self,
        _job: Job,
    ) -> crate::server::jobs::JobStoreFuture<'a, anyhow::Result<String>> {
        Box::pin(async move {
            assert!(
                !self.advisory_full,
                "legacy full stores must be rejected before create"
            );
            Err(crate::server::jobs::JobStoreFull.into())
        })
    }
    fn get<'a>(
        &'a self,
        id: &str,
    ) -> crate::server::jobs::JobStoreFuture<'a, anyhow::Result<Option<Job>>> {
        self.inner.get(id)
    }
    fn update<'a>(
        &'a self,
        id: &str,
        f: Box<dyn FnOnce(&mut Job) + Send>,
    ) -> crate::server::jobs::JobStoreFuture<'a, anyhow::Result<()>> {
        self.inner.update(id, f)
    }
    fn next_queued<'a>(
        &'a self,
    ) -> crate::server::jobs::JobStoreFuture<'a, anyhow::Result<Option<String>>> {
        self.inner.next_queued()
    }
    fn requeue<'a>(
        &'a self,
        id: &str,
    ) -> crate::server::jobs::JobStoreFuture<'a, anyhow::Result<()>> {
        self.inner.requeue(id)
    }
    fn is_full<'a>(&'a self) -> crate::server::jobs::JobStoreFuture<'a, bool> {
        Box::pin(async move { self.advisory_full })
    }
}

#[tokio::test]
async fn test_submit_job_handles_advisory_and_atomic_capacity_rejections() {
    for advisory_full in [false, true] {
        let mut state = jobs_state(test_engine(), RuntimeLimits::default());
        Arc::get_mut(&mut state)
            .unwrap()
            .jobs
            .as_mut()
            .unwrap()
            .store = Arc::new(AdmissionStore {
            inner: InMemoryJobStore::new(RuntimeLimits::default()),
            advisory_full,
        });
        let error = submit_job(State(state), Query(ExportParams::default()), short_wav())
            .await
            .unwrap_err();
        assert_queue_full(error).await;
    }
}

#[tokio::test]
async fn test_shutdown_drains_pending_creates_and_rejects_late_uploads() {
    use super::super::jobs_api::submit_job_for_using as submit;
    use crate::server::jobs::{JobEvent, job_event_channel};
    use futures_util::{FutureExt, future::pending, poll};

    let limits = RuntimeLimits::default();
    let state = jobs_state(test_engine(), limits.clone());
    let jobs = state.jobs.as_ref().unwrap();
    let (release, gate) = tokio::sync::oneshot::channel();
    let (tx, mut rx) = job_event_channel();
    let create = |job| async move {
        gate.await?;
        let id = jobs.store.create(job).await?;
        jobs.store.subscribe(&id, tx).await?;
        Ok(id)
    };
    let params = ExportParams::default();
    let first = submit(jobs, &limits, params.clone(), short_wav(), create);
    let blocked = submit(jobs, &limits, params, short_wav(), |_| pending());
    let mut second = Box::pin(blocked);
    tokio::pin!(first);
    assert!(poll!(&mut first).is_pending());
    assert!(poll!(&mut second).is_pending());
    state.shutdown.cancel();
    let drain = jobs.queue.cancel_all_queued();
    tokio::pin!(drain);
    assert!(poll!(&mut drain).is_pending());
    let late = submit_job(State(state.clone()), job_query(""), short_wav());
    let response = late.now_or_never().unwrap().unwrap_err();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    release.send(()).unwrap();
    let accepted = first.now_or_never().unwrap().unwrap();
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    assert!(poll!(&mut drain).is_pending());
    drop(second);
    assert!(poll!(&mut drain).is_ready());
    assert!(matches!(rx.try_recv(), Ok(JobEvent::Cancelled)));
    assert!(rx.is_closed() && rx.is_empty());
    assert!(jobs.store.next_queued().await.unwrap().is_none());
}

#[tokio::test]
async fn test_job_sse_ends_after_terminal_even_with_job_snapshot() {
    let state = jobs_state(test_engine(), RuntimeLimits::default());
    let store = &state.jobs.as_ref().unwrap().store;
    let id = store
        .create(Job::queued(Bytes::new(), ExportParams::default()))
        .await
        .unwrap();
    let response = job_events(State(state.clone()), Path(id.clone()))
        .await
        .unwrap()
        .into_response();
    // A cloned job can retain a sender independently of the store.
    let snapshot = store.get(&id).await.unwrap().unwrap();
    assert_eq!(snapshot.event_channels.len(), 1);
    store
        .transition(&id, crate::server::jobs::JobTransition::Cancel)
        .await
        .unwrap();
    let bytes = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        axum::body::to_bytes(response.into_body(), 1024),
    )
    .await
    .expect("terminal event ends the response")
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&bytes).unwrap(),
        "data: {\"type\":\"cancelled\"}\n\n"
    );
    drop(snapshot);
}

#[test]
fn test_job_event_encoding_failure_produces_no_frame() {
    use crate::server::http::jobs_api::job_event_frame;
    let invalid = std::collections::BTreeMap::from([((1, 2), 3)]);
    assert!(job_event_frame(&invalid).is_none());
    assert!(job_event_frame(&crate::server::jobs::JobEvent::Done).is_some());
}
