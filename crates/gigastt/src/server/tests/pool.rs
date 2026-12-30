use super::mock_engine;
use crate::server::checkout::{reserve, waiters};
use crate::server::metrics;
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
    let engines = arc_swap::ArcSwap::from_pointee(engine);
    let registry = metrics::register_server_metrics();
    let check = |interactive, batch| {
        registry.sample_pools(&engines);
        assert_gauges(&registry.render_prometheus(), interactive, batch);
    };
    for split in [true, false] {
        let engine = engines.load_full();
        let pool = engine.pool_for_batch();
        let slot = reserve(pool).await.unwrap();
        let mut pending = Box::pin(reserve(pool));
        assert!(poll!(&mut pending).is_pending());
        if split {
            check([1, 0], Some([0, 1]));
            let interactive = timeout(Duration::from_secs(1), reserve(&engine.pool))
                .await
                .unwrap()
                .unwrap();
            drop(pending);
            check([0, 0], Some([0, 0]));
            drop(slot);
            check([0, 0], Some([1, 0]));
            drop(interactive);
            check([1, 0], Some([1, 0]));
            engines.store(std::sync::Arc::new(mock_engine().0));
        } else {
            check([0, 1], None);
            drop(pending);
            drop(slot);
            check([1, 0], None);
        }
    }
}

fn assert_gauges(text: &str, interactive: [usize; 2], batch: Option<[usize; 2]>) {
    assert_pool(text, "pool", interactive);
    if let Some(pair) = batch {
        assert_pool(text, "batch_pool", pair);
    } else {
        assert!(!text.lines().any(|l| l.starts_with("gigastt_batch_pool_")));
    }
}

fn assert_pool(text: &str, pool: &str, [available, waiters]: [usize; 2]) {
    for (name, value) in [("available", available), ("waiters", waiters)] {
        let sample = format!("gigastt_{pool}_{name} {value}");
        assert!(text.lines().any(|l| l == sample), "{sample}");
    }
}
