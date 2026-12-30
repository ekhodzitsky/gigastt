use super::*;
use crate::server::jobs::RealJobExecutor;
use arc_swap::ArcSwap;
use gigastt_core::error::GigasttError;
use gigastt_core::inference::Engine;
use tokio_util::sync::CancellationToken;

fn mock_engine() -> (Arc<Engine>, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    gigastt_core::test_support::write_rnnt_layout(tmp.path()).expect("layout");
    let engine = gigastt_core::test_support::load_rnnt_engine(tmp.path(), 1).expect("engine");
    (Arc::new(engine), tmp)
}

fn setup(engine: Arc<Engine>) -> (Arc<InMemoryJobStore>, RealJobExecutor) {
    let limits = test_limits();
    let store = Arc::new(InMemoryJobStore::new(limits.clone()));
    let engine = Arc::new(ArcSwap::new(engine));
    let limits = Arc::new(ArcSwap::from_pointee(limits));
    let executor = RealJobExecutor::new(engine, limits, CancellationToken::new());
    (store, executor)
}

#[tokio::test(start_paused = true)]
async fn test_real_executor_transcribes_short_wav() {
    let (engine, _tmp) = mock_engine();
    let (store, executor) = setup(engine);
    let body = Bytes::from(gigastt_core::test_support::pcm16_wav(&[0; 320], 16_000));
    let job = Job::queued(body.clone(), ExportParams::default());
    let id = store.create(job).await.expect("create");

    let start = tokio::time::Instant::now();
    let result = executor
        .execute(&id, store, body, ExportParams::default())
        .await
        .expect("executor");
    // A finished job must not wait for the next 500 ms progress tick.
    assert!(start.elapsed() < std::time::Duration::from_millis(500));
    assert!(result.text.is_empty());
    assert!(result.duration_s > 0.0);
}

#[tokio::test]
async fn test_executor_rejects_invalid_audio_before_checkout() {
    let (engine, _tmp) = mock_engine();
    let (store, executor) = setup(engine.clone());
    let params = ExportParams {
        codec: Some("pcmu".into()),
        sample_rate: Some(4000),
        ..Default::default()
    };
    let body = Bytes::from_static(&[0xff; 800]);
    let id = store
        .create(Job::queued(body.clone(), params.clone()))
        .await
        .unwrap();
    store.transition(&id, JobTransition::Start).await.unwrap();
    let error = executor
        .execute(&id, store.clone(), body, params)
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid input: incompatible audio parameters"
    );
    assert!(!super::is_retryable_error(&error));
    assert!(store.get(&id).await.unwrap().unwrap().abort.is_none());
    assert_eq!(engine.pool_for_batch().available(), 1);
}

#[tokio::test]
async fn test_real_executor_rejects_unknown_variant() {
    let (engine, _tmp) = mock_engine();
    let (store, executor) = setup(engine);
    let params = ExportParams {
        variant: Some("does-not-exist".into()),
        ..ExportParams::default()
    };
    let job = Job::queued(Bytes::from(vec![1, 2, 3]), params.clone());
    let id = store.create(job).await.expect("create");

    let err = executor
        .execute(&id, store, Bytes::from(vec![1, 2, 3]), params)
        .await
        .expect_err("unknown variant");
    assert!(
        format!("{err:#}").contains("not loaded"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn test_jobs_file_zero_context_rejects_conflicting_modes_with_explicit_error() {
    let mut options = ExportParams::default();
    assert!(validate_file_zero_context_params(&options).is_ok());
    options.channels = Some("split".into());
    let error = validate_file_zero_context_params(&options).unwrap_err();
    assert_eq!(sanitize_job_error(&error), FILE_ZERO_CONTEXT_PARAMS_ERROR);
    assert!(!is_retryable_error(&error));
    let message = "private /path".into();
    let other = GigasttError::InvalidInput { message };
    assert_eq!(sanitize_job_error(&other.into()), "Transcription failed.");
    options.channels = None;
    options.diarization = Some(true);
    assert!(validate_file_zero_context_params(&options).is_err());
    options.diarization = None;
    options.vad = Some(true);
    assert!(validate_file_zero_context_params(&options).is_err());
    options.vad = Some(false);
    options.hotwords = Some("".into());
    assert!(validate_file_zero_context_params(&options).is_ok());
    options.hotwords = Some("тест".into());
    assert!(validate_file_zero_context_params(&options).is_err());
}

#[tokio::test(start_paused = true)]
async fn test_cancelled_checkout_preserves_the_slot() {
    for release in [false, true] {
        check_cancelled_checkout(release, false).await;
        check_cancelled_checkout(release, true).await;
    }
}

async fn start_raw_job(store: &InMemoryJobStore) -> (String, Bytes, ExportParams) {
    // Raw input skips the blocking header probe. First poll reaches checkout.
    let params = ExportParams {
        codec: Some("pcmu".into()),
        sample_rate: Some(8000),
        ..Default::default()
    };
    let body = Bytes::from_static(&[0xff; 800]);
    let job = Job::queued(body.clone(), params.clone());
    let id = store.create(job).await.unwrap();
    store.transition(&id, JobTransition::Start).await.unwrap();
    (id, body, params)
}

async fn check_cancelled_checkout(release: bool, at_deadline: bool) {
    use tokio::time::{Duration, advance, timeout};
    let (engine, _tmp) = mock_engine();
    let pool = engine.pool_for_batch();
    let mut held = Some(pool.checkout().await.unwrap());
    let (store, executor) = setup(engine.clone());
    let (id, body, params) = start_raw_job(&store).await;
    let (tx, mut rx) = job_event_channel();
    store.subscribe(&id, tx).await.unwrap();
    let task = executor.execute(&id, store.clone(), body, params);
    tokio::pin!(task);
    assert!(futures_util::poll!(&mut task).is_pending());
    assert!(store.get(&id).await.unwrap().unwrap().abort.is_some());
    tokio::task::yield_now().await;
    if at_deadline {
        // Restart the 20 ms abort poll just before checkout expires.
        let deadline = Duration::from_secs(test_limits().pool_checkout_timeout_secs);
        let gap = Duration::from_millis(2);
        advance(deadline - gap).await;
        assert!(futures_util::poll!(&mut task).is_pending());
        advance(gap).await;
    }
    if release {
        drop(held.take());
    }
    store.transition(&id, JobTransition::Cancel).await.unwrap();
    let result = timeout(Duration::from_millis(100), task).await.unwrap();
    let error = result.unwrap_err().downcast::<GigasttError>().unwrap();
    assert!(matches!(error, GigasttError::Cancelled));
    assert_eq!(crate::server::checkout::waiters(pool), 0);
    let terminal = std::iter::from_fn(|| rx.try_recv().ok()).find(JobEvent::is_terminal);
    assert!(matches!(terminal, Some(JobEvent::Cancelled)));
    assert!(rx.is_closed() && rx.is_empty());
    drop(held);
    let next = timeout(Duration::from_secs(1), pool.checkout()).await;
    drop(next.expect("lost slot").unwrap());
    assert_eq!(pool.available(), 1);
}

#[tokio::test(start_paused = true)]
async fn test_cancelled_wait_does_not_let_later_sockets_overtake_jobs_after_reload() {
    let (old, _tmp) = mock_engine();
    let _old_socket = old.pool.checkout().await.unwrap();
    let engines = Arc::new(ArcSwap::new(old.clone()));
    let executor = RealJobExecutor::new(
        engines.clone(),
        Arc::new(ArcSwap::from_pointee(test_limits())),
        CancellationToken::new(),
    );
    let store = Arc::new(InMemoryJobStore::new(test_limits()));
    let (id, body, params) = start_raw_job(&store).await;
    let mut cancelled = Box::pin(executor.execute(&id, store.clone(), body, params));
    assert!(futures_util::poll!(&mut cancelled).is_pending());
    tokio::task::yield_now().await;
    store.transition(&id, JobTransition::Cancel).await.unwrap();
    let result = cancelled.await;
    let error = result.unwrap_err().downcast::<GigasttError>().unwrap();
    assert!(matches!(error, GigasttError::Cancelled));

    let (new, _tmp) = mock_engine();
    engines.store(new.clone());
    let held = new.pool.checkout().await.unwrap();
    let (second, body, params) = start_raw_job(&store).await;
    let mut job = Box::pin(executor.execute(&second, store, body, params));
    assert!(futures_util::poll!(&mut job).is_pending());
    tokio::task::yield_now().await;
    drop(held);
    let mut socket = Box::pin(crate::server::checkout::reserve(&new.pool));
    assert!(futures_util::poll!(&mut socket).is_pending());
    assert!(job.await.unwrap().duration_s > 0.0);
    drop(socket.await.unwrap());
    assert_eq!(new.pool.available(), 1);
    assert_eq!(crate::server::checkout::waiters(&old.pool), 0);
}
