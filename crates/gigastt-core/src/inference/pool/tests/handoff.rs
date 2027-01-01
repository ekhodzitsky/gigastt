use super::Pool;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering::SeqCst},
    mpsc,
};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

#[derive(Default)]
struct Signal(AtomicBool);

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.store(true, SeqCst);
    }
}

#[test]
fn test_pool_cancel_after_delivery_returns_slot() -> Result<(), super::PoolError> {
    let pool = Pool::new(vec![42]);
    let held = pool.checkout_blocking()?;
    let mut first = Box::pin(pool.checkout());
    let mut next = std::pin::pin!(pool.checkout());
    let signal = Arc::new(Signal::default());
    let waker = Waker::from(signal.clone());
    let mut cx = Context::from_waker(&waker);
    assert!(first.as_mut().poll(&mut cx).is_pending());
    assert!(next.as_mut().poll(&mut cx).is_pending());
    drop(held);
    assert!(signal.0.swap(false, SeqCst));
    assert_eq!(pool.waiters(), 1);
    drop(first);
    assert!(signal.0.load(SeqCst), "next waiter was not woken");
    assert!(matches!(next.poll(&mut cx), Poll::Ready(Ok(slot)) if *slot == 42));
    assert_eq!(pool.available(), 1);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore = "thread contention stress test")]
fn test_pool_concurrent_return_wakes_checkout() {
    let pool = Pool::new(vec![42]);
    let signal = Arc::new(Signal::default());
    let waker = Waker::from(signal.clone());
    let mut cx = Context::from_waker(&waker);
    let (tx, rx) = mpsc::sync_channel(0);
    let (done, returned) = mpsc::channel();
    std::thread::scope(move |scope| {
        scope.spawn(move || {
            for held in rx {
                drop(held);
                assert!(done.send(()).is_ok());
            }
        });
        for _ in 0..10_000 {
            let mut future = std::pin::pin!(pool.checkout());
            signal.0.store(false, SeqCst);
            assert!(tx.send(pool.try_checkout()).is_ok());
            let mut result = future.as_mut().poll(&mut cx);
            assert!(returned.recv_timeout(Duration::from_secs(5)).is_ok());
            if result.is_pending() {
                assert!(signal.0.load(SeqCst), "missed session return");
                result = future.poll(&mut cx);
            }
            assert!(matches!(result, Poll::Ready(Ok(slot)) if *slot == 42));
        }
    });
}
