//! Build both roles concurrently, then join them before using or removing their files.
use gigastt_revision_tools::pair::parallel;
use std::{
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

#[test]
fn test_builds_overlap_and_results_stay_in_role_order() {
    let (begin, started) = mpsc::channel();
    let (finish, finished) = mpsc::channel();
    let started = Mutex::new(started);
    let finished = Mutex::new(finished);
    let result = parallel(|side| {
        if side == 0 {
            begin.send(())?;
            finished
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))?;
            Ok("base")
        } else {
            started
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))?;
            finish.send(())?;
            Ok("candidate")
        }
    });
    assert_eq!(result.unwrap(), ["base", "candidate"]);
}

#[test]
fn test_failure_on_either_side_joins_the_other_build() {
    for failed in 0..2 {
        let completed = AtomicBool::new(false);
        let result = parallel(|side| {
            anyhow::ensure!(side != failed, "compilation failed");
            completed.store(true, Ordering::SeqCst);
            Ok(())
        });
        let message = format!("{:#}", result.unwrap_err());
        assert!(message.contains(["base", "candidate"][failed]));
        assert!(message.contains("compilation failed"));
        assert!(completed.load(Ordering::SeqCst));
    }
}

#[test]
fn test_worker_panic_and_peer_failure_return_both_errors() {
    let error = parallel::<()>(|side| {
        assert_ne!(side, 0, "worker panic");
        anyhow::bail!("candidate failed to compile");
    })
    .unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("base"));
    assert!(message.contains("panicked"));
    assert!(message.contains("candidate failed to compile"));
}
