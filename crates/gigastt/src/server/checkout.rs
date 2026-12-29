use gigastt_core::inference::{OwnedReservation, SessionPool, SessionTriplet};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};
use tokio::time::{Duration, sleep};

type Queue = tokio::sync::Mutex<()>;
type Slot = OwnedReservation<SessionTriplet>;
static QUEUES: Mutex<BTreeMap<usize, Weak<Queue>>> = Mutex::new(BTreeMap::new());

pub(super) fn waiters(pool: &SessionPool) -> usize {
    let queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let key = std::ptr::from_ref(pool).addr();
    pool.waiters() + queues.get(&key).map_or(0, Weak::strong_count)
}

// Waiters borrow the pool, keeping its address unique across engine reloads.
fn queue(pool: &SessionPool) -> Arc<Queue> {
    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    queues.retain(|_, queue| queue.strong_count() > 0);
    let entry = queues.entry(std::ptr::from_ref(pool).addr()).or_default();
    let queue = entry.upgrade().unwrap_or_default();
    *entry = Arc::downgrade(&queue);
    queue
}

// Only the FIFO head retries. Dropping a request cannot lose a handoff.
pub(super) async fn reserve(pool: &SessionPool) -> anyhow::Result<Slot> {
    let _head = queue(pool).lock_owned().await;
    loop {
        if let Some(slot) = pool.try_checkout()? {
            return Ok(slot.into_owned());
        }
        sleep(Duration::from_millis(1)).await;
    }
}
