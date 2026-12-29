use super::*;

#[tokio::test]
async fn test_soft_drain_releases_previous_before_warmup() {
    let previous = Arc::new(7);
    let weak = Arc::downgrade(&previous);
    assert!(drain_previous(previous, true, Duration::ZERO).await);
    assert!(weak.upgrade().is_none());
}

#[tokio::test]
async fn test_soft_drain_times_out_when_shared() {
    let previous = Arc::new(7);
    assert!(!drain_previous(previous.clone(), true, Duration::from_millis(30)).await);
    assert!(drain_previous(previous.clone(), false, Duration::ZERO).await);
}

#[tokio::test]
async fn test_failed_release_does_not_report_soft_drain() {
    struct FailedRelease;
    impl Drop for FailedRelease {
        fn drop(&mut self) {
            panic!("previous engine failed to drop");
        }
    }
    assert!(!drain_previous(Arc::new(FailedRelease), true, Duration::ZERO).await);
    assert!(drain_previous(Arc::new(FailedRelease), false, Duration::ZERO).await);
}
