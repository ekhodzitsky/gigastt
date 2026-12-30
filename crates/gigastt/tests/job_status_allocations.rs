//! Allocation regression for completed-job polling; no model is required.
use axum::body::{Bytes, to_bytes};
use axum::extract::{Path, State};
use axum::{Json, Router, response::IntoResponse, routing::get};
use gigastt::inference::{TranscribeResult, WordInfo};
use gigastt::server::{
    RuntimeLimits,
    http::{self, AppState, ExportParams, JobServerState},
    jobs::{InMemoryJobStore, Job, JobQueue, JobStatus, JobStore},
};
use reqwest::{Client, RequestBuilder};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio::time::timeout;

#[path = "job_status_allocations/report.rs"]
mod report;

struct CountingAllocator;
thread_local! {
    static BYTES: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}
// SAFETY: all allocation operations delegate unchanged to System; counting is thread-local.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.with(|bytes| {
            if let Some(n) = bytes.get() {
                bytes.set(Some((n.0 + 1, n.1 + layout.size())));
            }
        });
        // SAFETY: forward the caller's valid layout to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from this system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[tokio::test(flavor = "current_thread")]
async fn test_status_allocation_does_not_scale_with_completed_transcript() {
    let store = InMemoryJobStore::new(RuntimeLimits::default());
    let job = completed("x".repeat(8 * 1024 * 1024), 0);
    let id = store.create(job).await.unwrap();
    BYTES.with(|bytes| bytes.set(Some((0, 0))));
    let status = store.status(&id).await.unwrap().unwrap();
    let allocated = BYTES.with(|bytes| bytes.replace(None).unwrap());
    assert_eq!(status.status, JobStatus::Done);
    assert!(
        allocated.1 < 4096,
        "status allocated {allocated:?} (allocations, bytes)"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "synthetic concurrent polling benchmark; run explicitly with --nocapture"]
async fn benchmark_completed_status_polling() {
    let store = Arc::new(InMemoryJobStore::new(RuntimeLimits::default()));
    let job = completed("x".repeat(8 * 1024 * 1024), 0);
    let id = store.create(job).await.unwrap();
    for legacy in [true, false] {
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..4 {
            tasks.spawn(poll_status(store.clone(), id.clone(), legacy));
        }
        let mut samples: Vec<_> = tasks.join_all().await.into_iter().flatten().collect();
        samples.sort_unstable();
        let n = samples.len();
        eprintln!(
            "legacy={legacy} allocations/poll={} bytes/poll={} p50_ns={} p99_ns={}",
            samples.iter().map(|(_, (a, _))| a).sum::<usize>() / n,
            samples.iter().map(|(_, (_, b))| b).sum::<usize>() / n,
            samples[n / 2].0,
            samples[n * 99 / 100].0
        );
    }
}

async fn poll_status(
    store: Arc<InMemoryJobStore>,
    id: String,
    legacy: bool,
) -> Vec<(u128, (usize, usize))> {
    let mut samples = Vec::with_capacity(200);
    for _ in 0..200 {
        BYTES.with(|bytes| bytes.set(Some((0, 0))));
        let started = Instant::now();
        if legacy {
            let job = store.get(&id).await.unwrap().unwrap();
            // Match the old HTTP projection, including its owned id.
            std::hint::black_box((
                job.id.clone(),
                job.status,
                job.error.clone(),
                job.partial.as_ref().and_then(|partial| partial.get()),
            ));
        } else {
            std::hint::black_box(store.status(&id).await.unwrap().unwrap());
        }
        let sample = started.elapsed().as_nanos();
        let allocated = BYTES.with(|bytes| bytes.replace(None).unwrap());
        samples.push((sample, allocated));
        tokio::task::yield_now().await;
    }
    samples
}

// One result download at a time. Notify the two other clients at handler entry.
static ENTERED: Notify = Notify::const_new();
static HANDLER_NS: AtomicU64 = AtomicU64::new(0);

async fn result(state: State<Arc<AppState>>, path: Path<String>) -> impl IntoResponse {
    ENTERED.notify_one();
    let start = Instant::now();
    let response = http::get_job_result(state, path).await;
    HANDLER_NS.store(start.elapsed().as_nanos() as u64, Ordering::Release);
    response
}

struct Listener {
    store: Arc<InMemoryJobStore>,
    base: String,
    status: String,
    _server: tokio_util::task::AbortOnDropHandle<()>,
}

fn queued() -> Job {
    Job::queued(Bytes::new(), ExportParams::default())
}

async fn listen() -> Listener {
    let store = Arc::new(InMemoryJobStore::new(RuntimeLimits::default()));
    let status = store.create(queued()).await.unwrap();
    let dir = tempfile::tempdir().unwrap();
    gigastt_core::test_support::write_rnnt_layout(dir.path()).unwrap();
    let engine = gigastt_core::test_support::load_rnnt_engine(dir.path(), 1).unwrap();
    let queue = JobQueue::new(store.clone(), 1, 0, Default::default());
    let state = Arc::new(AppState {
        engine: Arc::new(arc_swap::ArcSwap::from_pointee(engine)),
        engine_builder: None,
        reload_lock: Default::default(),
        limits: Default::default(),
        metrics_registry: None,
        shutdown: Default::default(),
        tracker: Default::default(),
        jobs: Some(JobServerState {
            queue,
            store: store.clone(),
        }),
    });
    let app = Router::new()
        .route("/v1/jobs/{id}", get(http::get_job).delete(http::cancel_job))
        .route("/v1/jobs/{id}/result", get(result))
        .with_state(state);
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/jobs", socket.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
    Listener {
        store,
        base,
        status,
        _server: tokio_util::task::AbortOnDropHandle::new(server),
    }
}

type Reply = (Bytes, u128, u128);

async fn fetch(request: RequestBuilder, code: u16) -> Reply {
    let start = Instant::now();
    let response = request.send().await.unwrap();
    let headers = start.elapsed().as_nanos();
    assert_eq!(response.status(), code);
    let bytes = response.bytes().await.unwrap();
    (bytes, headers, start.elapsed().as_nanos())
}

async fn download(client: &Client, url: &str, other: Option<&Listener>) -> (Reply, u128, u128) {
    let requests = if let Some(o) = other {
        let id = o.store.create(queued()).await.unwrap();
        let status = client.get(format!("{}/{}", o.base, o.status));
        Some((status, client.delete(format!("{}/{id}", o.base))))
    } else {
        None
    };
    let (reply, (status, cancel)) = tokio::join!(fetch(client.get(url), 200), async {
        ENTERED.notified().await;
        let Some((s, c)) = requests else {
            return (0, 0);
        };
        let (a, b) = tokio::join!(fetch(s, 200), fetch(c, 204));
        (a.2, b.2)
    });
    (reply, status, cancel)
}

fn completed(text: String, count: usize) -> Job {
    let words = (0..count)
        .map(|i| {
            let t = i as f64 * 0.4;
            WordInfo::new("example", t, t + 0.3, 0.97, Some(0))
        })
        .collect();
    let mut job = queued();
    job.status = JobStatus::Done;
    job.result = Some(TranscribeResult {
        text,
        words,
        duration_s: if count == 0 { 1.0 } else { count as f64 * 0.4 },
        confidence: (count > 0).then_some(0.97),
    });
    job
}

fn response(data: TranscribeResult) -> http::TranscribeResponse {
    http::TranscribeResponse {
        text: data.text,
        words: data.words,
        duration: data.duration_s,
        confidence: data.confidence,
        segments: None,
        diarization: None,
    }
}

async fn run_case(size: &str, job: Job) {
    let source = listen().await;
    let control = listen().await;
    let expected = response(job.result.clone().unwrap());
    let id = source.store.create(job).await.unwrap();
    let url = format!("{}/{id}/result", source.base);
    let client = Client::new();
    let mut modes = [
        ("solo", None),
        ("same", Some(&source)),
        ("separate", Some(&control)),
    ];
    for i in -3..30 {
        modes.rotate_left(1);
        for (mode, other) in modes {
            let start = Instant::now();
            let copy = source.store.get(&id).await.unwrap().unwrap();
            let get_ns = start.elapsed().as_nanos();
            drop(std::hint::black_box(copy));
            let start = Instant::now();
            let json = Json(&expected).into_response();
            let serialize = start.elapsed().as_nanos();
            let reference = to_bytes(json.into_body(), usize::MAX).await.unwrap();
            let request = timeout(Duration::from_secs(60), download(&client, &url, other));
            let ((body, headers, total), status, cancel) = request.await.unwrap();
            assert!(body == reference);
            let handler = HANDLER_NS.load(Ordering::Acquire);
            if i >= 0 {
                eprintln!(
                    "RESULT,{size},{mode},{i},{get_ns},{handler},{serialize},{headers},{total},{status},{cancel},{}",
                    body.len()
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[ignore = "synthetic job-result latency benchmark, run with --nocapture"]
async fn benchmark_job_result_phases() {
    for (size, bytes, count) in [
        ("small", 128, 16),
        ("medium", 80 * 1024, 10_240),
        ("large", 8 * 1024 * 1024, 65_536),
    ] {
        run_case(size, completed("example ".repeat(bytes / 8), count)).await;
    }
}
