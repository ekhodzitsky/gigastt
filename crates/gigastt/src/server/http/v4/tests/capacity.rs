//! Controlled native completion, upload saturation and checkout deadlines.
use super::*;

pub(super) struct BlockingDecoder {
    entered: Arc<tokio::sync::Notify>,
    released: Arc<AtomicBool>,
    observed: Arc<AtomicBool>,
    pub(super) calls: Arc<AtomicUsize>,
}

impl Drop for BlockingDecoder {
    fn drop(&mut self) {
        // Unblock native work even when a test panics before normal shutdown.
        self.released.store(true, Ordering::Relaxed);
    }
}

impl BlockingDecoder {
    pub(super) fn new() -> Self {
        Self {
            entered: Arc::new(tokio::sync::Notify::new()),
            released: Arc::new(AtomicBool::new(false)),
            observed: Arc::new(AtomicBool::new(false)),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(super) fn decoder(&self, expected_limit: Option<f64>) -> NativeRun {
        let entered = self.entered.clone();
        let released = self.released.clone();
        let observed = self.observed.clone();
        let calls = self.calls.clone();
        Arc::new(move |_, limit, _, abort| {
            if let Some(expected) = expected_limit {
                assert_eq!(limit, Some(expected));
            }
            calls.fetch_add(1, Ordering::Relaxed);
            entered.notify_one();
            while !released.load(Ordering::Relaxed) {
                if abort.load(Ordering::Relaxed) {
                    observed.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(GigasttError::Cancelled)
        })
    }

    pub(super) async fn wait_until_entered(&self) {
        tokio::time::timeout(Duration::from_secs(2), self.entered.notified())
            .await
            .unwrap();
    }

    pub(super) async fn check_native_completion(&self, runner: &FileRunner) {
        assert_eq!(runner.slot.available_permits(), 0);
        // Let the native fake acknowledge the abort before actually returning.
        tokio::time::timeout(Duration::from_secs(2), async {
            while !self.observed.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        self.released.store(true, Ordering::Relaxed);
        runner.tracker.close();
        tokio::time::timeout(Duration::from_secs(2), runner.tracker.wait())
            .await
            .unwrap();
        assert_eq!(runner.slot.available_permits(), 1);
    }
}

pub(super) fn start_run(
    runner: FileRunner,
    abort: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<Result<TranscribeResult, RunError>> {
    tokio::spawn(async move {
        runner
            .run(
                Bytes::from_static(b"fixture"),
                LanguageHint::default(),
                abort,
            )
            .await
    })
}

pub(super) async fn saturate(
    server: &TestServer,
    blocking: &BlockingDecoder,
) -> (String, serde_json::Value) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !server
            .client
            .get(server.url("/ready"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let upload = || server.post("/v1/transcribe").body("fixture");
    let first = tokio::spawn(upload().send());
    blocking.wait_until_entered().await;
    let busy = upload().send().await.unwrap();
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    let retry_after = busy.headers()["retry-after"].to_str().unwrap().to_owned();
    let payload: serde_json::Value = busy.json().await.unwrap();
    blocking.released.store(true, Ordering::Relaxed);
    first.await.unwrap().unwrap();
    (retry_after, payload)
}

pub(super) async fn file_wait(runner: &FileRunner, start: tokio::time::Instant) -> Duration {
    let outcome = runner
        .run(
            Bytes::from_static(b"fixture"),
            LanguageHint::default(),
            Arc::new(AtomicBool::new(false)),
        )
        .await;
    assert!(matches!(outcome, Err(RunError::PoolTimeout)));
    start.elapsed()
}

pub(super) async fn native_wait(runner: &FileRunner, start: tokio::time::Instant) -> Duration {
    let outcome = tokio::time::timeout(
        Duration::from_secs(runner.limits.pool_checkout_timeout_secs),
        runner.slot.clone().acquire_owned(),
    )
    .await;
    assert!(outcome.is_err());
    start.elapsed()
}

pub(super) async fn check_timeout_response(runner: &FileRunner, expected: u64) {
    assert_eq!(config::pool_retry_after_secs(&runner.limits), expected);
    assert_eq!(
        config::pool_retry_after_ms(&runner.limits),
        (expected * 1000) as u32
    );
    let response = api_run_error(RunError::PoolTimeout, runner).into_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], expected.to_string());
    let payload: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(payload["retry_after_ms"], expected * 1000);
}
