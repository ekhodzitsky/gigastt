use super::Pool;
use std::task::{Context, Waker};

#[test]
fn test_pool_cancel_after_delivery_returns_slot() {
    let pool = Pool::new(vec![42]);
    let held = pool.checkout_blocking().unwrap();
    let mut pending = Box::pin(pool.checkout());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(pending.as_mut().poll(&mut cx).is_pending());
    drop(held);
    assert_eq!(pool.waiters(), 0);
    drop(pending);
    assert_eq!(*pool.try_checkout().unwrap().unwrap(), 42);
}
