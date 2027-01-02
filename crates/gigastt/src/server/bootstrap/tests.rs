use super::*;

#[test]
fn test_request_path_parsing() {
    for (line, expected) in [
        ("GET /health HTTP/1.1\r\nHost: x\r\n\r\n", "/health"),
        ("GET /ready?x=1 HTTP/1.1\r\n\r\n", "/ready"),
        ("POST /v1/transcribe HTTP/1.1\r\n", "/v1/transcribe"),
        ("garbage", "/"),
        ("", "/"),
    ] {
        assert_eq!(request_path(line.as_bytes()), expected);
    }
}

#[test]
fn test_bootstrap_response_codes() {
    let (status, health) = bootstrap_response("/health", "9.9.9");
    assert_eq!(status, "200 OK");
    assert!(health.contains("\"model\":\"loading\""));
    assert!(health.contains("\"version\":\"9.9.9\""));
    let (status, ready) = bootstrap_response("/ready", "9.9.9");
    assert_eq!(status, "503 Service Unavailable");
    assert!(ready.contains("\"reason\":\"initializing\""));
    let (status, other) = bootstrap_response("/v1/transcribe", "9.9.9");
    assert_eq!(status, "503 Service Unavailable");
    assert!(other.contains("\"code\":\"initializing\""));
}

async fn probe(request: &[u8]) -> Result<String> {
    let (mut client, server) = tokio::io::duplex(2048);
    let task = tokio::spawn(handle_bootstrap_conn(server, "1.2.3"));
    client.write_all(request).await?;
    let mut response = String::new();
    client.read_to_string(&mut response).await?;
    task.await?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .context("missing header boundary")?;
    let length = format!("content-length: {}", body.len());
    assert!(headers.lines().any(|line| line == length));
    assert!(headers.contains("connection: close"));
    Ok(response)
}

#[tokio::test]
async fn test_handle_bootstrap_conn_health_over_duplex() -> Result<()> {
    let resp = probe(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").await?;
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "got: {resp}");
    assert!(resp.contains("\"status\":\"ok\""));
    assert!(resp.contains("\"model\":\"loading\""));
    Ok(())
}

#[tokio::test]
async fn test_handle_bootstrap_conn_ready_is_503() -> Result<()> {
    let resp = probe(b"GET /ready?verbose=1 HTTP/1.1\r\n\r\n").await?;
    assert!(resp.starts_with("HTTP/1.1 503"), "got: {resp}");
    assert!(resp.contains("\"status\":\"not_ready\""));
    assert!(resp.contains("\"reason\":\"initializing\""));
    Ok(())
}
