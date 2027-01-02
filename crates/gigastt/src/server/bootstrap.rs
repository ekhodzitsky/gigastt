//! Serve probes on the API socket until the engine finishes loading.
//! This keeps long model downloads visible to health checks without rebinding.
//! Health reports loading (200), readiness reports initializing (503), and
//! other requests receive a startup error (503).

use anyhow::{Context, Result};
use gigastt_core::inference::Engine;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Read budget for the request line. Probes send a tiny request; we only need
/// the first line, so a slow or oversized client is dropped rather than served.
const READ_TIMEOUT: Duration = Duration::from_secs(2);

/// Borrow the listener so dropping startup releases the port without a task join.
pub(super) async fn load_engine(
    listener: &tokio::net::TcpListener,
    load: impl Future<Output = Result<Engine>> + Send + 'static,
    shutdown: &mut tokio::sync::oneshot::Receiver<()>,
) -> Result<Option<Engine>> {
    let mut loader = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(load));
    let mut probes = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            biased;
            _ = &mut *shutdown => return Ok(None),
            result = &mut loader => {
                let engine = result.context("engine load task panicked")??;
                // Let accepted probes finish their bounded reads across handoff.
                probes.detach_all();
                return Ok(Some(engine));
            }
            _ = probes.join_next(), if !probes.is_empty() => {}
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    probes.spawn(handle_bootstrap_conn(stream, env!("CARGO_PKG_VERSION")));
                }
                Err(e) => tracing::warn!("bootstrap accept error: {e}"),
            },
        }
    }
}

/// Serve a single bootstrap response on `stream`, then let the connection close.
///
/// Generic over the stream type so it can be unit-tested over an in-memory
/// duplex pipe without a real socket.
pub(crate) async fn handle_bootstrap_conn<S>(mut stream: S, version: &str)
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut buf = [0u8; 1024];
    let n = match tokio::time::timeout(READ_TIMEOUT, stream.read(&mut buf)).await {
        Ok(Ok(n)) if n > 0 => n,
        // Timeout, EOF, or read error: nothing actionable, just drop the conn.
        _ => return,
    };

    let path = request_path(&buf[..n]);
    let (status_line, body) = bootstrap_response(path, version);

    let response = format!(
        "HTTP/1.1 {status_line}\r\n\
         content-type: application/json\r\n\
         content-length: {len}\r\n\
         connection: close\r\n\
         \r\n\
         {body}",
        len = body.len(),
    );
    // A departing probe cannot be retried. Always attempt the final flush.
    drop(stream.write_all(response.as_bytes()).await);
    drop(stream.flush().await);
}

/// Extract the request-target path from a raw HTTP/1.1 request, stripping any
/// query string. Returns `/` when the request can't be parsed.
fn request_path(req: &[u8]) -> &str {
    let line_end = req
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(req.len());
    let line = std::str::from_utf8(&req[..line_end]).unwrap_or("");
    // Request line: "<METHOD> <PATH> HTTP/1.1" — take the second whitespace token.
    let raw_path = line.split_whitespace().nth(1).unwrap_or("/");
    raw_path.split('?').next().unwrap_or("/")
}

/// Map a request path to a `(status-line, json-body)` bootstrap response.
fn bootstrap_response(path: &str, version: &str) -> (&'static str, String) {
    match path {
        "/health" => (
            "200 OK",
            format!(r#"{{"status":"ok","model":"loading","version":"{version}"}}"#),
        ),
        "/ready" => (
            "503 Service Unavailable",
            r#"{"status":"not_ready","reason":"initializing"}"#.to_string(),
        ),
        _ => (
            "503 Service Unavailable",
            r#"{"error":"server is starting up","code":"initializing"}"#.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests;
