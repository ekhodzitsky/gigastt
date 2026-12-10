use super::*;
use crate::consumer::{
    SAMPLES,
    tests::{ready, terminal},
};
use std::{net::TcpListener, thread};
use tungstenite::{
    accept_hdr,
    handshake::server::{Request, Response},
    protocol::{CloseFrame, frame::coding::CloseCode},
};

#[test]
fn test_loopback_native_transport_accepts_exact_packets_and_normal_close() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || serve(listener));
    let base = Loopback::new(&format!("http://{address}")).unwrap();
    stream(&base, Profile::Ctc, &vec![0; SAMPLES * 2]).unwrap();
    server.join().unwrap();
}

// tungstenite's required callback returns its owned HTTP error response.
#[allow(clippy::result_large_err)]
fn open_mock(listener: TcpListener) -> WebSocket<TcpStream> {
    let (socket, _) = listener.accept().unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    socket
        .set_write_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    accept_hdr(socket, |request: &Request, mut response: Response| {
        assert_eq!(
            request.uri().query().unwrap(),
            "transcript_style=raw&future_context_ms=320&model_family=gigaam_v4&model_head=ctc"
        );
        assert_eq!(
            request.headers().get(SEC_WEBSOCKET_PROTOCOL).unwrap(),
            PROTOCOL
        );
        response
            .headers_mut()
            .insert(SEC_WEBSOCKET_PROTOCOL, PROTOCOL.parse().unwrap());
        Ok(response)
    })
    .unwrap()
}

fn serve(listener: TcpListener) {
    let mut ws = open_mock(listener);
    ws.send(Message::Text(ready(Profile::Ctc).to_string().into()))
        .unwrap();
    let packets = SAMPLES * 2 / PACKET_BYTES;
    for _ in 0..packets {
        assert_eq!(
            ws.read().unwrap(),
            Message::Binary(vec![0; PACKET_BYTES].into())
        );
    }
    assert_eq!(
        json_message(ws.read().unwrap()).unwrap(),
        serde_json::json!({"type":"stop"})
    );
    ws.send(Message::Text(terminal().to_string().into()))
        .unwrap();
    ws.close(Some(CloseFrame {
        code: CloseCode::Normal,
        reason: "".into(),
    }))
    .unwrap();
    let _ = ws.read();
    let _ = ws.flush();
}
