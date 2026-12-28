use super::super::{WS_PING_INTERVAL_SECS, WsMessage, receive_frame};
use std::time::Duration;
use tokio::time::{Instant, advance, timeout};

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
