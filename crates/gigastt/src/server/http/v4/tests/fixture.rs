//! File-profile fixtures using a loopback listener or an in-memory queue.
use super::*;

pub(super) fn fake_runner(decode: NativeRun) -> FileRunner {
    FileRunner {
        decode: Some(decode),
        style: TranscriptStyle::Raw,
        family: FileFamily::V4,
        job_store: None,
        slot: Arc::new(Semaphore::new(1)),
        limits: Arc::new(RuntimeLimits::default()),
        shutdown: CancellationToken::new(),
        tracker: TaskTracker::new(),
    }
}

pub(super) fn multilingual_state(
    store: Arc<InMemoryJobStore>,
    expected: LanguageHint,
) -> Arc<FileState> {
    let default: LanguageHint = "ru".parse().unwrap();
    let mut runner = fake_runner(Arc::new(move |body, _, hint, _| {
        assert_eq!(body, Bytes::from_static(b"fixture"));
        assert_eq!(hint, expected);
        Ok(TranscribeResult {
            text: "test".into(),
            words: vec![],
            duration_s: 1.0,
            confidence: None,
        })
    }));
    runner.family = FileFamily::MultilingualV2(default);
    runner.job_store = Some(store.clone());
    let jobs = JobServerState {
        store: store.clone(),
        queue: JobQueue::new(store, 1, 0, CancellationToken::new()),
    };
    Arc::new(FileState {
        runner,
        jobs: Some(jobs),
        native_ws: None,
    })
}

pub(super) struct TestServer {
    addr: SocketAddr,
    pub(super) client: reqwest::Client,
    shutdown: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl TestServer {
    pub(super) fn start(
        config: ServerConfig,
        family: FileFamily,
        decode: NativeRun,
        timeout_secs: u64,
    ) -> Self {
        let addr = SocketAddr::from(([127, 0, 0, 1], config.port));
        let (shutdown, rx) = tokio::sync::oneshot::channel();
        let profile = FileProfile::new(decode, TranscriptStyle::Raw, family);
        let task = tokio::spawn(profile.serve(config, None, Some(rx)));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .unwrap();
        Self {
            addr,
            client,
            shutdown,
            task,
        }
    }

    pub(super) fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    pub(super) fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.client.post(self.url(path))
    }

    pub(super) async fn wait_until_ready(&self) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                assert!(!self.task.is_finished(), "server failed before readiness");
                if self.client.get(self.url("/ready")).send().await.is_ok() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    pub(super) async fn stop(self) {
        self.shutdown.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), self.task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}
