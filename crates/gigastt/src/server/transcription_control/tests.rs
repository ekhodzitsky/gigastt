use super::*;

#[tokio::test(start_paused = true)]
async fn test_stream_abort_tracks_shutdown_disconnect_and_completion() {
    enum End {
        Shutdown,
        Disconnect,
        Complete,
    }

    for (end, expected_abort) in [
        (End::Shutdown, true),
        (End::Disconnect, true),
        (End::Complete, false),
    ] {
        let (tx, rx) = tokio::sync::mpsc::channel::<()>(1);
        let shutdown = tokio_util::sync::CancellationToken::new();
        let tracker = tokio_util::task::TaskTracker::new();
        let (abort, guard) = stream_abort(&tx, shutdown.clone(), &tracker);
        tracker.close();
        match end {
            End::Shutdown => shutdown.cancel(),
            End::Disconnect => drop(rx),
            End::Complete => drop(guard),
        }
        tokio::time::timeout(std::time::Duration::from_secs(1), tracker.wait())
            .await
            .expect("watcher must retire after stream ends");
        assert_eq!(abort.load(Ordering::Relaxed), expected_abort);
    }
}

#[test]
fn test_abort_on_drop_sets_flag() {
    let flag = Arc::new(AtomicBool::new(false));
    {
        let _guard = AbortOnDrop(flag.clone());
        assert!(!flag.load(Ordering::Relaxed), "flag is clear while held");
    }
    assert!(
        flag.load(Ordering::Relaxed),
        "drop must flip the abort flag"
    );
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_times_out_and_aborts_without_progress() {
    // A run that never advances `progress` past the timeout must trip and
    // flip `abort` (so the real decode would cancel at its next window).
    let progress = Arc::new(AtomicU64::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::task::spawn(async {
        tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
        0u32
    });
    let start = tokio::time::Instant::now();
    let outcome = await_transcription_watchdog(handle, &progress, &abort, 1, &shutdown).await;
    assert!(matches!(outcome, WatchdogOutcome::TimedOut));
    assert_eq!(start.elapsed(), std::time::Duration::from_secs(1));
    assert!(abort.load(Ordering::Relaxed), "a trip must flip abort");
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_resets_on_progress_and_joins() {
    // A run that reports a window every 0.5 s never exhausts the 1 s
    // no-progress budget, so it joins normally and is not aborted.
    let progress = Arc::new(AtomicU64::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::task::spawn({
        let progress = progress.clone();
        async move {
            for window in 1..=4u64 {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                progress.store(window * 16_000, Ordering::Relaxed);
            }
            42u32
        }
    });
    let outcome = await_transcription_watchdog(handle, &progress, &abort, 1, &shutdown).await;
    assert!(matches!(outcome, WatchdogOutcome::Joined(Ok(42))));
    assert!(
        !abort.load(Ordering::Relaxed),
        "a steadily-progressing run must not be aborted"
    );
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_disabled_never_times_out() {
    // `timeout_secs == 0` disables the watchdog: even a long, silent run
    // joins without tripping and without abort.
    let progress = Arc::new(AtomicU64::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::task::spawn(async {
        tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
        5u32
    });
    let outcome = await_transcription_watchdog(handle, &progress, &abort, 0, &shutdown).await;
    assert!(matches!(outcome, WatchdogOutcome::Joined(Ok(5))));
    assert!(!abort.load(Ordering::Relaxed));
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_shutdown_flips_abort() {
    // A fired shutdown must flip `abort` so the run cancels at its next
    // window; the watchdog then joins the (now-cancelled) task.
    let progress = Arc::new(AtomicU64::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::task::spawn({
        let abort = abort.clone();
        async move {
            loop {
                if abort.load(Ordering::Relaxed) {
                    break 9u32;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
    });
    shutdown.cancel();
    // A generous timeout that must not be what ends the run.
    let outcome = await_transcription_watchdog(handle, &progress, &abort, 600, &shutdown).await;
    assert!(matches!(outcome, WatchdogOutcome::Joined(Ok(9))));
    assert!(abort.load(Ordering::Relaxed), "shutdown must flip abort");
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_stall_detection_is_bounded_after_early_progress() {
    let progress = Arc::new(AtomicU64::new(0));
    let abort = AtomicBool::new(false);
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::spawn({
        let progress = progress.clone();
        async move {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            progress.store(1, Ordering::Relaxed);
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
        }
    });
    let start = tokio::time::Instant::now();
    let outcome = await_transcription_watchdog(handle, &progress, &abort, 1, &shutdown).await;
    assert!(matches!(outcome, WatchdogOutcome::TimedOut));
    let elapsed = start.elapsed();
    assert!(
        elapsed >= std::time::Duration::from_millis(1010),
        "{elapsed:?}"
    );
    assert!(
        elapsed <= std::time::Duration::from_millis(1110),
        "{elapsed:?}"
    );
    assert!(abort.load(Ordering::Relaxed));
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_channel_transition_preserves_liveness() {
    let progress = Arc::new(AtomicU64::new(0));
    let abort = AtomicBool::new(false);
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::spawn({
        let progress = progress.clone();
        async move {
            for channel in 0..2 {
                for local_samples in 1..=3 {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    progress.store(channel * 3 + local_samples, Ordering::Relaxed);
                }
            }
        }
    });
    let start = tokio::time::Instant::now();
    let result = await_transcription_watchdog(handle, &progress, &abort, 1, &shutdown).await;
    assert!(matches!(result, WatchdogOutcome::Joined(Ok(()))));
    assert_eq!(start.elapsed(), std::time::Duration::from_secs(3));
    assert!(!abort.load(Ordering::Relaxed));
}

#[tokio::test(start_paused = true)]
async fn test_watchdog_disabled_still_cancels_on_shutdown() {
    let progress = AtomicU64::new(0);
    let abort = Arc::new(AtomicBool::new(false));
    let shutdown = tokio_util::sync::CancellationToken::new();
    let handle = tokio::spawn({
        let abort = abort.clone();
        let shutdown = shutdown.clone();
        async move {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            shutdown.cancel();
            while !abort.load(Ordering::Relaxed) {
                tokio::task::yield_now().await;
            }
        }
    });
    let start = tokio::time::Instant::now();
    let result = await_transcription_watchdog(handle, &progress, &abort, 0, &shutdown).await;
    assert!(matches!(result, WatchdogOutcome::Joined(Ok(()))));
    assert_eq!(start.elapsed(), std::time::Duration::from_secs(5));
    assert!(abort.load(Ordering::Relaxed));
}

#[tokio::test(start_paused = true)]
async fn test_extreme_watchdog_resets_on_progress_and_joins_after_shutdown() {
    for seconds in [i64::MAX as u64, u64::MAX] {
        let progress = Arc::new(AtomicU64::new(0));
        let abort = AtomicBool::new(false);
        let shutdown = tokio_util::sync::CancellationToken::new();
        let handle = tokio::spawn({
            let progress = progress.clone();
            let shutdown = shutdown.clone();
            async move {
                progress.store(1, Ordering::Relaxed);
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                shutdown.cancel();
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        });
        let outcome =
            await_transcription_watchdog(handle, &progress, &abort, seconds, &shutdown).await;
        assert!(matches!(outcome, WatchdogOutcome::Joined(Ok(()))));
        assert!(abort.load(Ordering::Relaxed));
    }
}
