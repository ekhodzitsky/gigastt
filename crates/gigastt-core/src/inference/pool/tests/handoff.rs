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

#[test]
#[cfg_attr(miri, ignore = "thread contention stress test")]
fn test_pool_concurrent_return_wakes_checkout() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    let pool = Pool::new(vec![42]);
    let returning = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::sync_channel(0);
    std::thread::scope(|scope| {
        let signal = &returning;
        scope.spawn(move || {
            for held in rx {
                while !signal.load(SeqCst) {
                    std::thread::yield_now();
                }
                drop(held);
                signal.store(false, SeqCst);
            }
        });
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..10_000 {
            tx.send(pool.try_checkout().unwrap().unwrap()).unwrap();
            let mut future = std::pin::pin!(pool.checkout());
            returning.store(true, SeqCst);
            let first = future.as_mut().poll(&mut cx);
            while returning.load(SeqCst) {
                std::thread::yield_now();
            }
            if first.is_pending() {
                assert!(future.poll(&mut cx).is_ready(), "missed session return");
            }
        }
        drop(tx);
    });
}
