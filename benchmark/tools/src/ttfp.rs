//! Real-time paced WebSocket measurement, reading events during each chunk interval.
use crate::{round, wav};
use anyhow::Result;
use serde_json::{Value, json};
use std::{
    io::ErrorKind,
    net::{SocketAddr, TcpStream},
    path::Path,
    thread,
    time::{Duration, Instant},
};
use tungstenite::{Message, WebSocket};

const CHUNK_INTERVAL: Duration = Duration::from_millis(100);

struct Events {
    started: Instant,
    first_partial: Option<Instant>,
    final_at: Option<Instant>,
    closed: bool,
}

impl Events {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            first_partial: None,
            final_at: None,
            closed: false,
        }
    }

    fn observe(&mut self, message: Message) -> Result<()> {
        let received = Instant::now();
        let data = match message {
            Message::Text(text) => text.as_bytes().to_vec(),
            Message::Binary(bytes) => bytes.to_vec(),
            Message::Close(_) => {
                self.closed = true;
                return Ok(());
            }
            _ => return Ok(()),
        };
        let payload: Value = serde_json::from_slice(&data)?;
        match payload.get("type").and_then(Value::as_str) {
            Some("partial") if self.first_partial.is_none() => self.first_partial = Some(received),
            Some("final") if self.final_at.is_none() => self.final_at = Some(received),
            _ => {}
        }
        Ok(())
    }

    fn wait_until(
        &mut self,
        socket: &mut WebSocket<TcpStream>,
        deadline: Instant,
        pace: bool,
    ) -> Result<()> {
        while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            if remaining.is_zero() {
                break;
            }
            if self.final_at.is_some() || self.closed {
                if pace {
                    thread::sleep(remaining);
                }
                break;
            }
            socket.get_mut().set_read_timeout(Some(remaining))?;
            match socket.read() {
                Ok(message) => self.observe(message)?,
                Err(tungstenite::Error::Io(error))
                    if matches!(error.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {}
                Err(tungstenite::Error::ConnectionClosed) => self.closed = true,
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    fn milliseconds(&self, event: Option<Instant>) -> Option<f64> {
        event.map(|at| round(at.duration_since(self.started).as_secs_f64() * 1000.0, 1))
    }
}

fn connect(port: u16) -> Result<WebSocket<TcpStream>> {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let timeout = Duration::from_secs(10);
    let stream = TcpStream::connect_timeout(&address, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.set_nodelay(true)?;
    let url = format!("ws://127.0.0.1:{port}/v1/ws");
    let (mut socket, _) = tungstenite::client(url, stream)?;
    loop {
        match socket.read()? {
            Message::Text(_) | Message::Binary(_) => break,
            Message::Close(_) => anyhow::bail!("WebSocket closed before ready"),
            _ => {}
        }
    }
    socket.send(Message::Text(
        json!({"type":"configure","sample_rate":16000})
            .to_string()
            .into(),
    ))?;
    Ok(socket)
}

fn measure_events(port: u16, pcm: &[u8]) -> Result<Events> {
    let mut socket = connect(port)?;
    let mut events = Events::new();
    for chunk in pcm.chunks(3200) {
        socket.send(Message::Binary(chunk.to_vec().into()))?;
        events.wait_until(&mut socket, Instant::now() + CHUNK_INTERVAL, true)?;
    }
    socket.send(Message::Text(json!({"type":"stop"}).to_string().into()))?;
    if events.final_at.is_none() && !events.closed {
        events.wait_until(&mut socket, Instant::now() + Duration::from_secs(60), false)?;
    }
    let _ = socket.close(None);
    Ok(events)
}

/// TTFP starts immediately before the first paced PCM chunk, not server loading.
pub fn measure(port: u16, path: &Path) -> Result<Value> {
    let wav = wav::read(path)?;
    let format = wav.format;
    if format.channels != 1 || format.width != 2 || format.rate != 16000 {
        return Ok(json!({"error":format!(
            "TTFP fixture must be 16 kHz mono PCM16 WAV (got ch={} width={} rate={})",
            format.channels, format.width, format.rate
        )}));
    }
    let events = measure_events(port, &wav.data)?;
    Ok(json!({
        "wav": path.to_string_lossy(),
        "audio_duration_ms": round(wav.duration() * 1000.0, 1),
        "time_to_first_partial_ms": events.milliseconds(events.first_partial),
        "finalization_lag_ms": events.milliseconds(events.final_at),
        "note": "Buffered/chunked streaming over offline decode; TTFP is not a sub-200ms claim. Compare against M1 baseline in docs/benchmarks.md."
    }))
}
