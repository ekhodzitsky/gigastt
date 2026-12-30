use super::handlers::bare_state;
use super::*;

#[test]
fn test_peer_is_loopback_guard() {
    for peer in ["127.0.0.1:5000", "[::1]:5000"] {
        assert!(peer_is_loopback(&peer.parse().unwrap()));
    }
    for peer in ["192.168.1.10:9876", "10.0.0.1:9876", "8.8.8.8:443"] {
        assert!(!peer_is_loopback(&peer.parse().unwrap()));
    }
}

async fn check_rejection(state: Arc<AppState>, peer: &str, status: StatusCode, code: &str) {
    let peer = axum::extract::ConnectInfo(peer.parse().unwrap());
    let resp = reload(peer, Query(Default::default()), State(state)).await;
    assert_eq!(resp.status(), status);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["code"], code);
}

#[tokio::test]
async fn test_reload_rejects_non_loopback_peer() {
    let mut state = bare_state(test_engine());
    Arc::get_mut(&mut state).unwrap().engine_builder = Some(Arc::new(|| {
        anyhow::bail!("builder must not run for a rejected peer")
    }));
    check_rejection(
        state,
        "203.0.113.7:40000",
        StatusCode::FORBIDDEN,
        "loopback_only",
    )
    .await;
}

#[tokio::test]
async fn test_reload_unsupported_when_no_builder() {
    check_rejection(
        bare_state(test_engine()),
        "127.0.0.1:40000",
        StatusCode::SERVICE_UNAVAILABLE,
        "reload_unsupported",
    )
    .await;
}

fn gated_reload() -> (
    Arc<AppState>,
    tokio::sync::oneshot::Receiver<()>,
    std::sync::mpsc::Sender<()>,
) {
    let (started, wait) = tokio::sync::oneshot::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let first = parking_lot::Mutex::new(Some((started, gate)));
    let mut state = bare_state(fresh_engine());
    Arc::get_mut(&mut state).unwrap().engine_builder = Some(Arc::new(move || {
        let gate = first.lock().take();
        if let Some((started, gate)) = gate {
            started.send(()).unwrap();
            gate.recv_timeout(std::time::Duration::from_secs(5))?;
        }
        Ok(Arc::into_inner(fresh_engine()).unwrap())
    }));
    (state, wait, release)
}

async fn request_reload(state: Arc<AppState>) -> StatusCode {
    reload(
        axum::extract::ConnectInfo("127.0.0.1:40000".parse().unwrap()),
        Query(Default::default()),
        State(state),
    )
    .await
    .status()
}

#[tokio::test]
async fn test_cancelled_reload_keeps_lock_until_builder_finishes() {
    let (state, started, release) = gated_reload();
    let original = state.engine.load_full();
    let request = tokio::spawn(request_reload(state.clone()));
    started.await.unwrap();
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    assert_eq!(request_reload(state.clone()).await, StatusCode::CONFLICT);
    release.send(()).unwrap();
    drop(state.reload_lock.lock().await);
    assert!(Arc::ptr_eq(&original, &state.engine.load_full()));
    assert_eq!(request_reload(state.clone()).await, StatusCode::OK);
    assert!(!Arc::ptr_eq(&original, &state.engine.load_full()));
}

#[tokio::test]
async fn test_shutdown_during_reload_preserves_closed_engine() {
    let (state, started, release) = gated_reload();
    let original = state.engine.load_full();
    let request = tokio::spawn(request_reload(state.clone()));
    started.await.unwrap();
    state.shutdown.cancel();
    state.close_pools();
    release.send(()).unwrap();
    assert_eq!(request.await.unwrap(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(Arc::ptr_eq(&original, &state.engine.load_full()));
    assert_eq!(request_reload(state).await, StatusCode::SERVICE_UNAVAILABLE);
}
