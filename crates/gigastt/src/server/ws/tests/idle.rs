use super::super::{WS_PING_INTERVAL_SECS, WsMessage, drain_session, receive_frame};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::time::{Instant, advance, sleep, timeout};
use tokio_util::sync::CancellationToken;

#[tokio::test(start_paused = true)]
async fn test_shutdown_takes_priority_at_the_session_deadline() {
    use super::super::{SessionEnd, session_deadline, session_end};

    let deadline = session_deadline(1);
    advance(Duration::from_millis(999)).await;
    assert!(session_end(false, deadline).is_none());
    assert!(matches!(
        session_end(true, deadline),
        Some(SessionEnd::Shutdown)
    ));
    advance(Duration::from_millis(1)).await;
    assert!(matches!(
        session_end(false, deadline),
        Some(SessionEnd::Expired)
    ));
    assert!(matches!(
        session_end(true, deadline),
        Some(SessionEnd::Shutdown)
    ));
}

#[tokio::test(start_paused = true)]
async fn test_only_inbound_frames_restart_idle_timeout() {
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let idle = Duration::from_secs(35);
    let ping = Duration::from_secs(WS_PING_INTERVAL_SECS);
    let start = Instant::now();
    let mut last = start;
    advance(ping).await;
    tx.send(WsMessage::Pong(Default::default())).await.unwrap();
    let pong = receive_frame(&mut rx, &mut last, idle).await.unwrap();
    assert!(matches!(pong, Some(WsMessage::Pong(_))));
    let wait = receive_frame(&mut rx, &mut last, idle);
    assert!(timeout(ping, wait).await.is_err());
    assert!(receive_frame(&mut rx, &mut last, idle).await.is_err());
    assert_eq!(start.elapsed(), ping + idle);
}

#[tokio::test(start_paused = true)]
async fn test_stalled_session_drops_writer_after_cap_or_shutdown() {
    for shutdown in [false, true] {
        let cancel = CancellationToken::new();
        let start = Instant::now();
        let deadline = start + Duration::from_secs(if shutdown { 60 } else { 1 });
        let (mut writer, mut reader) = tokio::io::duplex(1);
        let session = async move {
            writer.write_all(b"ab").await?;
            Ok(())
        };
        let signal = async {
            if shutdown {
                sleep(Duration::from_secs(1)).await;
                cancel.cancel();
            }
        };
        let run = drain_session(session, &cancel, deadline);
        let (result, ()) = tokio::join!(timeout(Duration::from_secs(2), run), signal);
        let err = result.expect("session stuck").unwrap_err();
        assert!(err.to_string().contains("WebSocket session did not finish"));
        assert!(start.elapsed() >= Duration::from_secs(1));
        let mut written = Vec::new();
        reader.read_to_end(&mut written).await.unwrap();
        assert_eq!(written, b"a");
    }
}

#[tokio::test(start_paused = true)]
async fn test_drain_preserves_delayed_final_write_error() {
    let cancel = CancellationToken::new();
    cancel.cancel();
    let session = async {
        sleep(Duration::from_millis(100)).await;
        anyhow::bail!("final write failed")
    };
    let err = drain_session(session, &cancel, Instant::now())
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "final write failed");
}

#[tokio::test(start_paused = true)]
async fn test_waiting_session_keeps_its_engine_across_reload() {
    use super::super::AdmittedSession;
    use arc_swap::ArcSwap;
    use gigastt_core::test_support::{load_rnnt_engine, write_rnnt_layout};
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    write_rnnt_layout(dir.path()).unwrap();
    let live = ArcSwap::from_pointee(load_rnnt_engine(dir.path(), 1).unwrap());
    let old = live.load_full();
    let held = old.pool.checkout().await.unwrap();
    let waiting = AdmittedSession::reserve(live.load_full());
    tokio::pin!(waiting);
    assert!(futures_util::poll!(&mut waiting).is_pending());

    live.store(Arc::new(load_rnnt_engine(dir.path(), 1).unwrap()));
    let new_session = timeout(
        Duration::from_secs(1),
        AdmittedSession::reserve(live.load_full()),
    )
    .await
    .unwrap()
    .unwrap();
    drop(held);
    let old_session = timeout(Duration::from_secs(1), waiting)
        .await
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&old_session.engine, &old));
    assert_eq!(old.pool.available(), 0);
    drop(old_session);
    assert_eq!(old.pool.available(), 1);
    assert_eq!(live.load().pool.available(), 0);
    drop(new_session);
    assert_eq!(live.load().pool.available(), 1);
}
