use super::*;

fn guard() -> ReloadGuard {
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    Arc::new(lock.try_lock_owned().unwrap())
}

async fn release<T: Send + Sync + 'static>(previous: Arc<T>, timeout: Option<Duration>) -> bool {
    drain_previous(previous, timeout, &guard(), CancellationToken::new()).await
}

#[tokio::test]
async fn test_soft_drain_releases_previous_before_warmup() {
    let previous = Arc::new(7);
    let weak = Arc::downgrade(&previous);
    assert!(release(previous, Some(Duration::ZERO)).await);
    assert!(weak.upgrade().is_none());
}

#[tokio::test]
async fn test_soft_drain_times_out_when_shared() {
    let previous = Arc::new(7);
    assert!(!release(previous.clone(), Some(Duration::from_millis(30))).await);
    assert!(release(previous.clone(), None).await);
}

#[tokio::test]
async fn test_failed_release_does_not_report_soft_drain() {
    struct FailedRelease;
    impl Drop for FailedRelease {
        fn drop(&mut self) {
            panic!("previous engine failed to drop");
        }
    }
    assert!(!release(Arc::new(FailedRelease), Some(Duration::ZERO)).await);
    assert!(release(Arc::new(FailedRelease), None).await);
}

#[tokio::test]
async fn test_shutdown_interrupts_detached_soft_drain() {
    let held = Arc::new(7);
    let previous = held.clone();
    let shutdown = CancellationToken::new();
    let token = shutdown.clone();
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    let guard = Arc::new(lock.clone().try_lock_owned().unwrap());
    let mut drain = Box::pin(drain_previous(
        previous,
        Some(Duration::from_secs(5)),
        &guard,
        token,
    ));
    assert!(futures_util::poll!(&mut drain).is_pending());
    drop(drain);
    drop(guard);
    assert!(lock.try_lock().is_err());
    shutdown.cancel();
    let _released = tokio::time::timeout(Duration::from_secs(1), lock.lock())
        .await
        .unwrap();
    assert_eq!(Arc::strong_count(&held), 1);
}
