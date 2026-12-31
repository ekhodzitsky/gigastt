// Exercise the streaming path against loopback HTTP responses.

const PAYLOAD: &[u8] = b"fake model bytes";

async fn serve_file(path: &str, response: wiremock::ResponseTemplate) -> wiremock::MockServer {
    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path(path))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

async fn serve_model() -> wiremock::MockServer {
    serve_file(
        "/model.onnx",
        wiremock::ResponseTemplate::new(200)
            .set_body_bytes(PAYLOAD)
            .insert_header("content-length", PAYLOAD.len().to_string()),
    )
    .await
}

async fn download_events(expected_sha256: Option<&str>) -> Vec<ProgressEvent> {
    let server = serve_model().await;
    let tmp = tempfile::tempdir().unwrap();
    let (sink, log) = ProgressSink::capturing();
    Download {
        url: &format!("{}/model.onnx", server.uri()),
        final_dest: &tmp.path().join("model.onnx"),
        expected_sha256,
        label: "model.onnx",
    }
    .run(&sink)
    .await
    .expect("download should succeed");
    log.lock().unwrap().clone()
}

async fn truncated_response() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    use tokio::io::AsyncReadExt as _;

    // Hand-rolled stub: hyper (and therefore wiremock) refuses to send a
    // body shorter than the declared content-length, so speak raw HTTP/1.1
    // instead — send the headers, a fraction of the promised body, then
    // close the socket to cut the stream.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub server");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        // Drain the tiny GET request so the response does not race it.
        let mut buf = [0u8; 1024];
        let _ = socket.read(&mut buf).await;
        let head = "HTTP/1.1 200 OK\r\ncontent-length: 4096\r\nconnection: close\r\n\r\n";
        socket.write_all(head.as_bytes()).await.expect("write head");
        socket
            .write_all(b"half of the model")
            .await
            .expect("write body");
        // The socket closes on drop, truncating the promised body.
    });

    (addr, server)
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_success() {
    let server = serve_model().await;
    let tmp = tempfile::tempdir().unwrap();
    let final_path = tmp.path().join("model.onnx");
    let url = format!("{}/model.onnx", server.uri());

    stream_to_partial_then_finalize(&url, &final_path, None, "model.onnx")
        .await
        .expect("download should succeed");

    assert!(final_path.exists());
    assert_eq!(std::fs::read(&final_path).unwrap(), PAYLOAD);
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_http_error() {
    let server = serve_file("/missing.onnx", wiremock::ResponseTemplate::new(404)).await;

    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join("missing.onnx");
    let url = format!("{}/missing.onnx", server.uri());

    let err = stream_to_partial_then_finalize(&url, &final_path, None, "missing.onnx")
        .await
        .expect_err("404 should fail");
    let msg = format!("{err}");
    assert!(msg.contains("404"), "error should mention 404: {msg}");
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_checksum_mismatch() {
    let server = serve_file(
        "/model.onnx",
        wiremock::ResponseTemplate::new(200).set_body_bytes(b"wrong bytes".as_slice()),
    )
    .await;

    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join("model.onnx");
    let url = format!("{}/model.onnx", server.uri());
    let wrong_hash = sha256_hex(b"different bytes");

    let err = stream_to_partial_then_finalize(&url, &final_path, Some(&wrong_hash), "model.onnx")
        .await
        .expect_err("checksum mismatch should fail");
    let msg = format!("{err}");
    assert!(
        msg.contains("SHA-256 mismatch"),
        "error should mention mismatch: {msg}"
    );
}

/// The RAII guard removes the staged partial on drop (early return) but
/// leaves it alone once disarmed (successful rename).
#[test]
fn test_partial_file_guard_drop_removes_staged_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let partial = tmp.path().join("model.onnx.partial");
    std::fs::write(&partial, b"half-written junk").expect("write partial");

    drop(PartialFileGuard::new(partial.clone()));
    assert!(!partial.exists(), "guard drop must remove the partial");

    std::fs::write(&partial, b"half-written junk").expect("write partial");
    PartialFileGuard::new(partial.clone()).disarm();
    assert!(partial.exists(), "disarmed guard must keep the partial");
}

/// A connection cut mid-stream leaves no orphan `.partial` behind: the
/// guard cleans up the staged bytes so a retry starts clean.
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_stream_error_removes_partial() {
    let (addr, server) = truncated_response().await;
    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join("model.onnx");
    let url = format!("http://{addr}/model.onnx");

    let err = stream_to_partial_then_finalize(&url, &final_path, None, "model.onnx")
        .await
        .expect_err("truncated body should fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("Download stream error"),
        "error should come from the stream read: {msg}"
    );
    server.await.expect("stub server task");

    assert!(!final_path.exists(), "final must not appear on failure");
    assert_no_partials(tmp.path());
}

/// End-to-end NDJSON contract on a local HTTP stub: the download of one
/// file emits a 100% `download` event followed by a `verify` event, and
/// every line round-trips through a JSON parser (true NDJSON).
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_json_event_sequence() {
    let events = download_events(Some(&sha256_hex(PAYLOAD))).await;
    assert_eq!(
        events.as_slice(),
        [
            ProgressEvent::Download {
                file: "model.onnx".to_string(),
                bytes_done: PAYLOAD.len() as u64,
                bytes_total: PAYLOAD.len() as u64,
            },
            ProgressEvent::Verify {
                file: "model.onnx".to_string(),
            },
        ]
    );
    // The integrator view: serialize each event to a line and parse it
    // back — the stream must be well-formed NDJSON with a phase tag.
    for event in events.iter() {
        let parsed: serde_json::Value =
            serde_json::from_str(&event.to_ndjson()).expect("event must be NDJSON");
        assert!(parsed.get("phase").is_some());
    }
}

/// No checksum pinned → no `verify` event (verification did not happen).
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_stream_to_partial_then_finalize_json_no_verify_without_checksum() {
    let events = download_events(None).await;
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, ProgressEvent::Verify { .. })),
        "no checksum -> no verify event: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ProgressEvent::Download { .. })),
        "download events expected: {events:?}"
    );
}
