use super::*;

async fn submit_and_wait(store: &dyn JobStore, body: &'static [u8], expected: JobStatus) -> Job {
    let job = Job::queued(Bytes::from_static(body), ExportParams::default());
    let id = store.create(job).await.unwrap();
    for _ in 0..50 {
        if store.get(&id).await.unwrap().unwrap().status == expected {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    let job = store.get(&id).await.unwrap().unwrap();
    assert_eq!(job.status, expected);
    job
}

fn spawn_workers(
    store: &Arc<dyn JobStore>,
    concurrency: usize,
    retries: u32,
    executor: impl JobExecution + Clone + 'static,
) -> (Arc<JobQueue>, tokio_util::task::TaskTracker) {
    let shutdown = tokio_util::sync::CancellationToken::new();
    let queue = JobQueue::new(store.clone(), concurrency, retries, shutdown);
    let tracker = tokio_util::task::TaskTracker::new();
    queue.spawn(executor, &tracker);
    (queue, tracker)
}

#[tokio::test(start_paused = true)]
async fn test_two_idle_workers_finish_a_burst_before_the_next_poll() {
    use tokio::time::{Duration, sleep};

    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![ok_result(), ok_result()])),
        delay_ms: 50,
    };
    let _workers = spawn_workers(&store, 2, 0, executor);

    // Let both workers observe an empty queue before submitting either job.
    sleep(Duration::from_millis(1)).await;
    let mut ids = Vec::new();
    for body in [b"1", b"2"] {
        let job = Job::queued(Bytes::from_static(body), ExportParams::default());
        ids.push(store.create(job).await.unwrap());
    }

    // A single wakeup would serialize two 50 ms jobs. Polling takes 100 ms.
    sleep(Duration::from_millis(75)).await;
    for id in ids {
        assert_eq!(
            store.get(&id).await.unwrap().unwrap().status,
            JobStatus::Done
        );
    }
}

fn one_job() -> Job {
    Job::queued(Bytes::from_static(b"x"), ExportParams::default())
}

async fn wait_for_start(rx: &mut tokio::sync::mpsc::Receiver<JobEvent>) {
    let event = tokio::time::timeout(std::time::Duration::from_secs(1), rx.recv())
        .await
        .expect("worker did not start");
    assert!(matches!(event, Some(JobEvent::Progress { .. })));
}

#[tokio::test(start_paused = true)]
async fn test_queue_cancellation_discards_result() {
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![ok_result()])),
        delay_ms: 300,
    };
    let id = store.create(one_job()).await.unwrap();
    let (tx, mut rx) = job_event_channel();
    store.subscribe(&id, tx).await.unwrap();
    let _workers = spawn_workers(&store, 1, 0, executor);
    wait_for_start(&mut rx).await;
    store.transition(&id, JobTransition::Cancel).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let job = store.get(&id).await.unwrap().unwrap();
    assert_eq!(job.status, JobStatus::Cancelled);
    assert!(job.result.is_none());
}

#[tokio::test(start_paused = true)]
async fn test_queue_cancel_all_queued_on_shutdown() {
    use JobStatus::{Cancelled, Done};
    let retryable = Err(anyhow::anyhow!("worker panicked"));
    for (result, expected) in [(retryable, Cancelled), (ok_result(), Done)] {
        let store = Arc::new(InMemoryJobStore::new(test_limits()));
        let token = tokio_util::sync::CancellationToken::new();
        let queue = JobQueue::new(store.clone(), 1, 1, token.clone());
        let tracker = tokio_util::task::TaskTracker::new();
        let id = store.create(one_job()).await.unwrap();
        let queued = store.create(one_job()).await.unwrap();
        let (tx, mut rx) = job_event_channel();
        store.subscribe(&id, tx).await.unwrap();
        let executor = MockExecutor {
            results: Arc::new(Mutex::new(vec![result])),
            delay_ms: 50,
        };
        queue.spawn(executor, &tracker);
        wait_for_start(&mut rx).await;
        token.cancel();
        queue.cancel_all_queued().await;
        tracker.close();
        tokio::time::timeout(std::time::Duration::from_secs(1), tracker.wait())
            .await
            .unwrap();
        let job = store.get(&id).await.unwrap().unwrap();
        assert_eq!(job.status, expected);
        assert_eq!(job.attempts, 1);
        assert!(job.body.is_empty());
        assert!(matches!(
            (rx.try_recv().unwrap(), expected),
            (JobEvent::Cancelled, Cancelled) | (JobEvent::Done, Done)
        ));
        assert!(rx.is_closed() && rx.is_empty());
        let waiting = store.get(&queued).await.unwrap().unwrap();
        assert_eq!(waiting.status, Cancelled);
        assert_eq!(waiting.attempts, 0);
    }
}

#[tokio::test]
async fn test_queue_concurrency_clamped_to_one() {
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![ok_result(), ok_result()])),
        delay_ms: 0,
    };
    // Pass 0; the queue must still spawn at least one worker.
    let _workers = spawn_workers(&store, 0, 0, executor);

    submit_and_wait(store.as_ref(), b"x", JobStatus::Done).await;
}

#[tokio::test]
async fn test_queue_non_retryable_error_fails_immediately() {
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![Err(anyhow::anyhow!(
            "Invalid audio: bad header"
        ))])),
        delay_ms: 0,
    };
    let _workers = spawn_workers(&store, 1, 3, executor);

    let job = submit_and_wait(store.as_ref(), b"x", JobStatus::Failed).await;
    assert_eq!(job.attempts, 1);
}

#[tokio::test]
async fn test_queue_timeout_fails_once() {
    // A deterministic inference_timeout must fail on its first and only
    // attempt — even with retry budget to spare — so a too-slow file can't
    // burn (max_retries + 1) × the timeout while the queue waits.
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        // Second result is queued but must never be consumed: no retry.
        results: Arc::new(Mutex::new(vec![
            Err(anyhow::anyhow!("inference_timeout")),
            ok_result(),
        ])),
        delay_ms: 0,
    };
    // Generous retry budget (3) — the point is that timeout ignores it.
    let _workers = spawn_workers(&store, 1, 3, executor);

    let job = submit_and_wait(store.as_ref(), b"x", JobStatus::Failed).await;
    assert_eq!(
        job.attempts, 1,
        "inference_timeout must fail once, not retry"
    );
}

#[tokio::test]
async fn test_queue_done_job_releases_body() {
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![ok_result()])),
        delay_ms: 0,
    };
    let _workers = spawn_workers(&store, 1, 0, executor);

    let job = submit_and_wait(store.as_ref(), b"audio-bytes", JobStatus::Done).await;
    assert!(job.body.is_empty());
}

#[tokio::test(start_paused = true)]
async fn test_queue_failed_job_releases_body_after_retries() {
    for retries in [0, 1, 2] {
        let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
        let lens = Arc::new(Mutex::new(Vec::new()));
        let executor = BodyLenRecorder { lens: lens.clone() };
        let _workers = spawn_workers(&store, 1, retries, executor);

        let job = submit_and_wait(store.as_ref(), b"audio-bytes", JobStatus::Failed).await;
        assert_eq!(job.attempts, retries + 1);
        // Every attempt must receive the full upload before terminal cleanup.
        assert_eq!(*lens.lock(), vec![11; retries as usize + 1]);
        assert!(job.body.is_empty());
    }
}

// One job per store. Extra reads after a retryable error fail, but transitions
// still work independently, as they would on a backend with atomic writes.
struct SingleReadStore {
    inner: InMemoryJobStore,
    last_attempt: Mutex<u32>,
}

impl JobStore for SingleReadStore {
    fn transition<'a>(
        &'a self,
        id: &str,
        transition: JobTransition,
    ) -> JobStoreFuture<'a, anyhow::Result<TransitionOutcome>> {
        self.inner.transition(id, transition)
    }
    fn get<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<Option<Job>>> {
        let read = self.inner.get(id);
        Box::pin(async move {
            let job = read.await?;
            if let Some(job) = &job {
                let mut last = self.last_attempt.lock();
                anyhow::ensure!(*last != job.attempts, "second read failed");
                *last = job.attempts;
            }
            Ok(job)
        })
    }
    fn create<'a>(&'a self, job: Job) -> JobStoreFuture<'a, anyhow::Result<String>> {
        self.inner.create(job)
    }
    fn update<'a>(
        &'a self,
        id: &str,
        f: Box<dyn FnOnce(&mut Job) + Send>,
    ) -> JobStoreFuture<'a, anyhow::Result<()>> {
        self.inner.update(id, f)
    }
    fn next_queued<'a>(&'a self) -> JobStoreFuture<'a, anyhow::Result<Option<String>>> {
        self.inner.next_queued()
    }
    fn requeue<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<()>> {
        self.inner.requeue(id)
    }
    fn is_full<'a>(&'a self) -> JobStoreFuture<'a, bool> {
        self.inner.is_full()
    }
}

#[tokio::test(start_paused = true)]
async fn test_queue_retry_limit_survives_repeated_read_failure() {
    for retries in [0, 1, 2] {
        let store = Arc::new(SingleReadStore {
            inner: InMemoryJobStore::new(test_limits()),
            last_attempt: Mutex::new(0),
        });
        let mut results: Vec<_> = (0..=retries)
            .map(|_| Err(anyhow::anyhow!("worker thread panicked")))
            .collect();
        results.push(ok_result()); // An extra attempt would incorrectly succeed.
        let executor = MockExecutor {
            results: Arc::new(Mutex::new(results)),
            delay_ms: 0,
        };
        let backend: Arc<dyn JobStore> = store.clone();
        let _workers = spawn_workers(&backend, 1, retries, executor);
        let job = submit_and_wait(&store.inner, b"x", JobStatus::Failed).await;
        assert_eq!(job.attempts, retries + 1);
    }
}
