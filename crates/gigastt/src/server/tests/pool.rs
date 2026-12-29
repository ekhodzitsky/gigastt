use super::mock_engine;
use crate::server::checkout::{reserve, waiters};
use crate::server::{http, metrics};
use futures_util::poll;
use tokio::time::{Duration, timeout};

#[tokio::test(start_paused = true)]
async fn test_shared_pool_preserves_fifo_when_head_cancelled_at_handoff() {
    let (engine, _dir) = mock_engine();
    let pool = &engine.pool;
    let held = reserve(pool).await.unwrap();
    let mut head = Box::pin(reserve(engine.pool_for_batch()));
    let mut next = Box::pin(reserve(pool));
    let mut last = Box::pin(reserve(engine.pool_for_batch()));
    assert!(poll!(&mut head).is_pending());
    assert!(poll!(&mut next).is_pending());
    assert!(poll!(&mut last).is_pending());
    assert_eq!(waiters(pool), 3);

    drop(held);
    drop(head);
    // Poll the youngest first while the slot is free. It cannot jump the queue.
    assert!(poll!(&mut last).is_pending());
    assert_eq!(waiters(pool), 2);
    let slot = timeout(Duration::from_secs(1), next)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(waiters(pool), 1);
    assert!(poll!(&mut last).is_pending());
    drop(slot);
    let slot = timeout(Duration::from_secs(1), last)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(waiters(pool), 0);
    drop(slot);
    assert_eq!(pool.available(), 1);
}

#[tokio::test(start_paused = true)]
async fn test_split_pool_waiters_and_capacity_are_independent() {
    let (mut engine, _dir) = mock_engine();
    let (other, _other_dir) = mock_engine();
    engine.batch_pool = Some(other.pool);
    let batch = engine.pool_for_batch();
    let registry = metrics::register_server_metrics();
    let check_batch = |available, waiting| {
        http::sample_batch_pool_gauges(&registry, &engine);
        let text = registry.render_prometheus();
        let capacity = format!("gigastt_batch_pool_available {available}");
        let count = format!("gigastt_batch_pool_waiters {waiting}");
        assert!(text.lines().any(|line| line == capacity));
        assert!(text.lines().any(|line| line == count));
    };
    let slot = reserve(batch).await.unwrap();
    let mut pending = Box::pin(reserve(batch));
    assert!(poll!(&mut pending).is_pending());
    check_batch(0, 1);
    assert_eq!(waiters(&engine.pool), 0);
    let interactive = timeout(Duration::from_secs(1), reserve(&engine.pool))
        .await
        .unwrap()
        .unwrap();
    drop(pending);
    check_batch(0, 0);
    drop(slot);
    check_batch(1, 0);
    assert_eq!(engine.pool.available(), 0);
    drop(interactive);
    assert_eq!(engine.pool.available(), 1);
}
