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

#[tokio::test(start_paused = true)]
async fn test_queue_non_retryable_error_fails_immediately() {
    for error in ["Invalid audio: bad header", "inference_timeout"] {
        let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
        let results = Arc::new(Mutex::new(vec![Err(anyhow::anyhow!(error)), ok_result()]));
        let executor = MockExecutor {
            results: results.clone(),
            delay_ms: 0,
        };
        let _workers = spawn_workers(&store, 1, 3, executor);
        let job = submit_and_wait(store.as_ref(), b"x", JobStatus::Failed).await;
        assert_eq!(job.attempts, 1, "{error}");
        assert_eq!(results.lock().len(), 1);
    }
}

#[tokio::test]
async fn test_queue_concurrency_clamped_to_one_and_done_job_releases_body() {
    let store: Arc<dyn JobStore> = Arc::new(InMemoryJobStore::new(test_limits()));
    let executor = MockExecutor {
        results: Arc::new(Mutex::new(vec![ok_result()])),
        delay_ms: 0,
    };
    let (queue, tracker) = spawn_workers(&store, 0, 0, executor.clone());
    queue.spawn(executor, &tracker);
    assert_eq!(tracker.len(), 1);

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

#[derive(Clone, Copy)]
enum Fault {
    Dequeue(u8),
    Before,
    After,
    Read,
    Unreadable,
    Cancel,
}
struct SingleReadStore {
    inner: InMemoryJobStore,
    last_attempt: Mutex<u32>,
    fault: Mutex<Option<Fault>>,
}

fn test_store(fault: Option<Fault>) -> Arc<SingleReadStore> {
    Arc::new(SingleReadStore {
        inner: InMemoryJobStore::new(test_limits()),
        last_attempt: Mutex::new(0),
        fault: Mutex::new(fault),
    })
}

impl JobStore for SingleReadStore {
    fn on_enqueue(&self) -> JobStoreFuture<'_, ()> {
        self.inner.on_enqueue()
    }
    fn transition<'a>(
        &'a self,
        id: &str,
        transition: JobTransition,
    ) -> JobStoreFuture<'a, anyhow::Result<TransitionOutcome>> {
        let inject = matches!(transition, JobTransition::Start | JobTransition::Cancel);
        let write = self.inner.transition(id, transition);
        let id = id.to_owned();
        Box::pin(async move {
            let fault = if inject { *self.fault.lock() } else { None };
            if let Some(Fault::Before | Fault::After | Fault::Cancel) = fault {
                self.fault.lock().take();
                if !matches!(fault, Some(Fault::Before)) {
                    write.await?;
                }
                if matches!(fault, Some(Fault::Cancel)) {
                    self.inner.transition(&id, JobTransition::Cancel).await?;
                }
                anyhow::bail!("write failed")
            }
            write.await
        })
    }
    fn get<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<Option<Job>>> {
        let read = self.inner.get(id);
        Box::pin(async move {
            let fault = *self.fault.lock();
            if matches!(fault, Some(Fault::Read)) {
                self.fault.lock().take();
                anyhow::bail!("first read failed")
            }
            anyhow::ensure!(!matches!(fault, Some(Fault::Unreadable)), "read failed");
            let job = read.await?;
            if let Some(job) = &job
                && !matches!(fault, Some(Fault::Dequeue(_)))
                && job.status == JobStatus::Processing
            {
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
        if let Some(Fault::Dequeue(left)) = self.fault.lock().as_mut()
            && *left > 0
        {
            *left -= 1;
            return Box::pin(async { anyhow::bail!("dequeue failed") });
        }
        self.inner.next_queued()
    }
    fn requeue<'a>(&'a self, id: &str) -> JobStoreFuture<'a, anyhow::Result<()>> {
        self.inner.requeue(id)
    }
    fn is_full<'a>(&'a self) -> JobStoreFuture<'a, bool> {
        self.inner.is_full()
    }
}

async fn drain(store: Arc<dyn JobStore>) {
    let token = tokio_util::sync::CancellationToken::new();
    token.cancel();
    JobQueue::new(store, 1, 0, token).cancel_all_queued().await;
}

#[tokio::test]
async fn test_shutdown_recovers_one_failed_cancel_without_duplicate_events() {
    for fault in [Fault::Before, Fault::After, Fault::Dequeue(1)] {
        let store = test_store(Some(fault));
        let id = store.create(one_job()).await.unwrap();
        let (tx, mut rx) = job_event_channel();
        store.inner.subscribe(&id, tx).await.unwrap();
        drain(store.clone()).await;
        let job = store.inner.get(&id).await.unwrap().unwrap();
        assert_eq!(job.status, JobStatus::Cancelled);
        assert!(job.body.is_empty());
        assert_eq!(job.attempts, 0);
        assert!(matches!(rx.try_recv(), Ok(JobEvent::Cancelled)));
        assert!(rx.is_closed() && rx.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn test_dequeue_failures_bound_drain_and_preserve_worker_fifo() {
    let store = test_store(Some(Fault::Dequeue(3)));
    store.create(one_job()).await.unwrap();
    let longer = Job::queued(Bytes::from_static(b"ab"), ExportParams::default());
    store.create(longer).await.unwrap();
    drain(store.clone()).await;
    assert!(matches!(*store.fault.lock(), Some(Fault::Dequeue(1))));
    let lens = Arc::new(Mutex::new(Vec::new()));
    let backend: Arc<dyn JobStore> = store.clone();
    let _workers = spawn_workers(&backend, 1, 0, BodyLenRecorder { lens: lens.clone() });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(lens.lock().is_empty());
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(*lens.lock(), [1, 2]);
}

#[tokio::test(start_paused = true)]
async fn test_queue_retry_limit_survives_repeated_read_failure() {
    for retries in [0, 1, 2] {
        let store = test_store(None);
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

#[tokio::test(start_paused = true)]
async fn test_claim_recovers_once_without_overriding_cancellation() {
    use Fault::*;
    for fault in [Before, After, Read, Cancel, Unreadable] {
        let store = test_store(Some(fault));
        let id = store.inner.create(one_job()).await.unwrap();
        let (tx, mut rx) = job_event_channel();
        store.inner.subscribe(&id, tx).await.unwrap();
        let results = Arc::new(Mutex::new(vec![ok_result()]));
        let executor = MockExecutor {
            results: results.clone(),
            delay_ms: 0,
        };
        let backend: Arc<dyn JobStore> = store.clone();
        let _workers = spawn_workers(&backend, 2, 0, executor);
        wait_for_start(&mut rx).await;
        let job = store.inner.get(&id).await.unwrap().unwrap();
        assert_eq!(job.attempts, 1);
        let expected = usize::from(matches!(fault, Cancel | Unreadable));
        assert_eq!(results.lock().len(), expected);
        assert!(matches!(
            (rx.try_recv().unwrap(), fault),
            (JobEvent::Done, Before | After | Read)
                | (JobEvent::Cancelled, Cancel)
                | (JobEvent::Failed { .. }, Unreadable)
        ));
        assert!(rx.is_closed() && rx.is_empty());
    }
}
