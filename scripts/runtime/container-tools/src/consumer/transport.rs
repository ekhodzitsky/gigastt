//! Loopback-only HTTP/WS transport with bounded payloads and absolute deadlines.
use super::{PACKET_BYTES, PROTOCOL, Profile, Termination, check_ready};
use anyhow::{Context, Result, ensure};
use reqwest::{
    Url,
    blocking::{Client, Response},
    redirect::Policy,
};
use serde_json::Value;
use std::{
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    thread,
    time::{Duration, Instant},
};
use tungstenite::{
    Message, WebSocket,
    client::{IntoClientRequest, client_with_config},
    http::header::SEC_WEBSOCKET_PROTOCOL,
    protocol::WebSocketConfig,
};

const RESPONSE_LIMIT: usize = 1024 * 1024;
const READY_LIMIT: Duration = Duration::from_secs(120);
const READY_REQUEST: Duration = Duration::from_secs(3);
const OPEN_LIMIT: Duration = Duration::from_secs(10);
const STOP_LIMIT: Duration = Duration::from_secs(120);
const CLOSE_LIMIT: Duration = Duration::from_secs(5);

pub struct Loopback {
    url: Url,
    address: SocketAddr,
}

impl Loopback {
    pub fn new(raw: &str) -> Result<Self> {
        let url = Url::parse(raw)?;
        ensure!(
            raw.starts_with("http://127.0.0.1:")
                && url.scheme() == "http"
                && url.host_str() == Some("127.0.0.1")
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
                && matches!(url.path(), "" | "/"),
            "loopback HTTP URL required"
        );
        let port = raw
            .trim_end_matches('/')
            .rsplit_once(':')
            .and_then(|(_, text)| text.parse::<u16>().ok())
            .filter(|&port| port > 0)
            .context("Explicit nonzero loopback port required")?;
        Ok(Self {
            url,
            address: SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
        })
    }

    fn http(&self, endpoint: &str) -> Result<Url> {
        Ok(self.url.join(endpoint)?)
    }

    fn ws(&self, profile: Profile) -> String {
        format!(
            "ws://{}/v1/ws?transcript_style=raw&future_context_ms=320{}",
            self.address,
            profile.ws_query()
        )
    }
}

pub fn http_client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(Policy::none())
        .timeout(STOP_LIMIT)
        .build()?)
}

pub fn wait_ready(client: &Client, base: &Loopback) -> Result<()> {
    let deadline = Instant::now() + READY_LIMIT;
    let url = base.http("/ready")?;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        ensure!(!remaining.is_zero(), "server did not become ready");
        let response = client
            .get(url.clone())
            .timeout(remaining.min(READY_REQUEST))
            .send();
        if response.is_ok_and(|value| value.status().as_u16() == 200) {
            return Ok(());
        }
        thread::sleep(
            deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_secs(1)),
        );
    }
}

fn read_json(response: Response) -> Result<Value> {
    let mut bytes = Vec::new();
    response
        .take((RESPONSE_LIMIT + 1) as u64)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= RESPONSE_LIMIT, "HTTP response too large");
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn transcribe(client: &Client, base: &Loopback, wav: Vec<u8>) -> Result<Value> {
    let response = client
        .post(base.http("/v1/transcribe")?)
        .header("Content-Type", "application/octet-stream")
        .body(wav)
        .timeout(STOP_LIMIT)
        .send()?;
    ensure!(
        response.status().as_u16() == 200,
        "Unexpected REST response status"
    );
    read_json(response)
}

/// Socket timeouts are recomputed for every read/write so a series of partial operations cannot extend a phase deadline.
struct DeadlineStream {
    stream: TcpStream,
    deadline: Instant,
}

impl DeadlineStream {
    fn remaining(&self) -> io::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "WebSocket deadline exceeded",
            ));
        }
        Ok(remaining)
    }

    fn limit(&mut self, duration: Duration) {
        self.deadline = Instant::now() + duration;
    }
}

impl Read for DeadlineStream {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(output)
    }
}

impl Write for DeadlineStream {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.flush()
    }
}

type Socket = WebSocket<DeadlineStream>;

fn connect(base: &Loopback, profile: Profile) -> Result<Socket> {
    let deadline = Instant::now() + OPEN_LIMIT;
    let stream = TcpStream::connect_timeout(&base.address, OPEN_LIMIT)?;
    let stream = DeadlineStream { stream, deadline };
    let mut request = base.ws(profile).into_client_request()?;
    request
        .headers_mut()
        .insert(SEC_WEBSOCKET_PROTOCOL, PROTOCOL.parse()?);
    let config = WebSocketConfig::default()
        .max_message_size(Some(RESPONSE_LIMIT))
        .max_frame_size(Some(RESPONSE_LIMIT));
    let (ws, response) = client_with_config(request, stream, Some(config))
        .map_err(|e| anyhow::anyhow!("WebSocket handshake failed: {e}"))?;
    ensure!(
        response
            .headers()
            .get(SEC_WEBSOCKET_PROTOCOL)
            .is_some_and(|value| value == PROTOCOL),
        "wrong WebSocket subprotocol"
    );
    Ok(ws)
}

fn json_message(message: Message) -> Result<Value> {
    match message {
        Message::Text(data) => Ok(serde_json::from_str(data.as_str())?),
        Message::Binary(data) => Ok(serde_json::from_slice(&data)?),
        _ => anyhow::bail!("Unexpected WebSocket data frame"),
    }
}

fn read_ready(ws: &mut Socket, profile: Profile) -> Result<()> {
    ws.get_mut().limit(OPEN_LIMIT);
    loop {
        match ws.read()? {
            Message::Ping(_) | Message::Pong(_) => continue,
            message => {
                let ready = json_message(message)?;
                println!("Ready {ready}");
                let capability = check_ready(&ready, profile)?;
                ensure!(
                    capability["max_packet_bytes"]
                        .as_u64()
                        .is_some_and(|value| value >= PACKET_BYTES as u64),
                    "packet cap too low"
                );
                return Ok(());
            }
        }
    }
}

fn send_fixture(ws: &mut Socket, pcm: &[u8]) -> Result<()> {
    ws.get_mut().limit(STOP_LIMIT);
    for packet in pcm.chunks(PACKET_BYTES) {
        ws.send(Message::Binary(packet.to_vec().into()))?;
    }
    ws.send(Message::Text(r#"{"type":"stop"}"#.into()))?;
    Ok(())
}

fn await_closed(ws: &mut Socket) -> Result<()> {
    ws.get_mut().limit(CLOSE_LIMIT);
    match ws.flush() {
        Err(tungstenite::Error::ConnectionClosed) | Err(tungstenite::Error::AlreadyClosed) => {
            return Ok(());
        }
        Err(error) => return Err(error.into()),
        Ok(()) => {}
    }
    loop {
        match ws.read() {
            Err(tungstenite::Error::ConnectionClosed) | Err(tungstenite::Error::AlreadyClosed) => {
                return Ok(());
            }
            Err(error) => return Err(error.into()),
            Ok(Message::Ping(_) | Message::Pong(_)) => continue,
            _ => anyhow::bail!("Unexpected data after close"),
        }
    }
}

fn await_final(ws: &mut Socket) -> Result<()> {
    ws.get_mut().limit(STOP_LIMIT);
    let mut terminal = Termination::default();
    loop {
        match ws.read()? {
            Message::Ping(_) | Message::Pong(_) => continue,
            Message::Close(frame) => {
                terminal.closed(frame.map(|value| u16::from(value.code)))?;
                return await_closed(ws);
            }
            message => {
                let value = json_message(message)?;
                println!("WS {value}");
                terminal.message(&value)?;
            }
        }
    }
}

pub fn stream(base: &Loopback, profile: Profile, pcm: &[u8]) -> Result<()> {
    let mut ws = connect(base, profile)?;
    read_ready(&mut ws, profile)?;
    send_fixture(&mut ws, pcm)?;
    await_final(&mut ws)
}

#[cfg(test)]
mod tests;
