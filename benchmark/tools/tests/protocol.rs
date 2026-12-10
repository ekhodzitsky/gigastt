//! Model-free localhost REST and paced WebSocket protocol checks.
use gigastt_benchmark_tools::{http, ttfp, wav};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    thread,
    time::{Duration, Instant},
};
use tungstenite::Message;

fn request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let method = line.trim().to_owned();
    let mut size = 0;
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
        if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
            size = value.trim().parse().unwrap();
        }
    }
    let mut data = vec![0u8; size];
    reader.read_exact(&mut data).unwrap();
    (method, data)
}

fn response(stream: &mut TcpStream, status: &str, body: &str) {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    stream.flush().unwrap();
}

#[test]
fn test_http_wait_ready_and_full_body_measurement() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = thread::spawn(move || {
        for status in ["503 Service Unavailable", "200 OK"] {
            let (mut stream, _) = listener.accept().unwrap();
            let (request, _) = request(&mut stream);
            assert!(request.starts_with("GET /ready "));
            response(&mut stream, status, "{}");
        }
        let (mut stream, _) = listener.accept().unwrap();
        let (request, audio) = request(&mut stream);
        assert!(request.starts_with("POST /v1/transcribe "));
        assert_eq!(audio, [1, 2, 3, 4]);
        response(&mut stream, "200 OK", r#"{"text":"  пример  "}"#);
    });
    let elapsed = http::wait_ready(port, Duration::from_secs(2)).unwrap();
    assert!(elapsed >= 0.09);
    let (text, elapsed) = http::transcribe(port, &[1, 2, 3, 4]).unwrap();
    assert_eq!(text, "пример");
    assert!(elapsed > 0.0);
    worker.join().unwrap();
}

fn wav_fixture(path: &Path) {
    let size = 8000u32;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((36 + size).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(16000u32.to_le_bytes());
    bytes.extend(32000u32.to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(size.to_le_bytes());
    bytes.resize(44 + size as usize, 0);
    fs::write(path, bytes).unwrap();
}

fn ws_mock(listener: TcpListener) -> Vec<usize> {
    let (stream, _) = listener.accept().unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut ws = tungstenite::accept(stream).unwrap();
    ws.send(Message::Text(r#"{"type":"ready"}"#.into()))
        .unwrap();
    let config = ws.read().unwrap().into_text().unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&config).unwrap()["sample_rate"],
        16000
    );
    let mut chunks = Vec::new();
    let first = Instant::now();
    loop {
        match ws.read().unwrap() {
            Message::Binary(data) => {
                chunks.push(data.len());
                if chunks.len() == 1 {
                    ws.send(Message::Text(r#"{"type":"partial","text":"x"}"#.into()))
                        .unwrap();
                }
            }
            Message::Text(text) if text.contains("stop") => {
                assert!(first.elapsed() >= Duration::from_millis(280));
                ws.send(Message::Text(r#"{"type":"final","text":"x"}"#.into()))
                    .unwrap();
                return chunks;
            }
            message => panic!("unexpected message: {message:?}"),
        }
    }
}

#[test]
fn test_streaming_ttfp_reads_partial_during_paced_chunks() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("audio.wav");
    wav_fixture(&path);
    assert_eq!(wav::duration(&path).unwrap(), 0.25);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = thread::spawn(move || ws_mock(listener));
    let report = ttfp::measure(port, &path).unwrap();
    assert_eq!(worker.join().unwrap(), [3200, 3200, 1600]);
    assert_eq!(report["audio_duration_ms"], 250.0);
    let partial = report["time_to_first_partial_ms"].as_f64().unwrap();
    let finalization = report["finalization_lag_ms"].as_f64().unwrap();
    assert!(partial < finalization);
    assert!(finalization >= 280.0);
}

#[cfg(unix)]
#[test]
fn test_server_preserves_flags_and_terminates_child() {
    use gigastt_benchmark_tools::server::{Config, Server};
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let binary = temp.path().join("mock-gigastt");
    let log = temp.path().join("args.txt");
    fs::write(&binary, "#!/bin/sh\nfor last in \"$@\"; do :; done\nprintf '%s\\n' \"$@\" > \"$last\"\nexec sleep 30\n").unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
    let process = Server::start(&Config {
        binary: binary.to_str().unwrap(),
        port: 12345,
        variant: "rnnt",
        pool_size: 1,
        encoder_threads: Some(2),
        model_dir: Some(&log),
    })
    .unwrap();
    let pid = process.pid();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !log.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    let args = fs::read_to_string(&log).unwrap();
    assert!(args.contains("--model-variant\nrnnt\n--punctuation\noff\n--itn\noff\n"));
    assert!(args.contains("--encoder-intra-threads\n2\n"));
    drop(process);
    let alive = nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), None);
    assert_eq!(alive, Err(nix::errno::Errno::ESRCH));
}
