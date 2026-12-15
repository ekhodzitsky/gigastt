use super::*;
use std::{sync::Barrier, thread};

#[test]
fn test_concurrent_reservations_cannot_exceed_session_limit() {
    let active = AtomicUsize::new(0);
    let callers = V4_STREAM_MAX_SESSIONS * 4;
    let start = Barrier::new(callers);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..callers)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    reserve(&active).is_ok()
                })
            })
            .collect();
        let admitted = workers.into_iter().map(|worker| worker.join().unwrap());
        assert_eq!(admitted.filter(|&ok| ok).count(), V4_STREAM_MAX_SESSIONS);
    });
    assert_eq!(active.load(Ordering::Acquire), V4_STREAM_MAX_SESSIONS);
    active.fetch_sub(1, Ordering::AcqRel);
    reserve(&active).unwrap();
    assert!(matches!(
        reserve(&active),
        Err(GigasttError::InvalidInput { .. })
    ));
}
