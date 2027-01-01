use super::*;
mod fixture;
use super::super::frames::{StreamAbort, StreamControl, await_decode};
use super::{
    protocol::{Command, command},
    publication::Snapshot,
    transport::{pcm16, send_within},
};
use axum::extract::ws::Message;
pub(crate) use fixture::{NativeTestMode, TestNativeSession};
use gigastt_core::inference::v4::{V4StreamingDelta, V4Token};
use gigastt_core::transcript::WordInfo;
use std::{sync::atomic::Ordering, time::Duration};

fn base() -> Selection {
    Selection {
        context: V4StreamContext::Ms320,
        style: TranscriptStyle::Raw,
        hint: None,
        head: PackHead::Rnnt,
    }
}

#[test]
fn test_v4_pcm16_even_unaligned_packet_geometry_and_exact_scale() {
    let samples = pcm16(&[0, 128, 255, 255, 0, 0, 255, 127], 8).unwrap();
    assert_eq!(samples, [-1., -1. / 32768., 0., 32767. / 32768.]);
    let code = |data: &[u8], cap| pcm16(data, cap).err().map(|error| error.code);
    assert_eq!(code(&[0, 0, 1], 10), Some("invalid_audio"));
    assert_eq!(code(&[0, 0, 1, 0], 2), Some("payload_too_large"));
    assert_eq!(code(&[0, 0, 1], 2), Some("payload_too_large"));
    assert_eq!(code(&[], 4), Some("invalid_audio"));
    assert!(pcm16(&[0; 32_000], 32_768).is_ok());
    assert_eq!(code(&[0; 32_002], 32_768), Some("payload_too_large"));
}

fn parse(q: &str, default: Selection) -> Result<Selection, Problem> {
    parse_selection(&format!("/v1/ws?{q}").parse().unwrap(), default)
}
#[test]
fn test_v4_query_rejects_unknown_duplicate_and_cross_family_selectors() {
    assert_eq!(
        parse("future_context_ms=640&transcript_style=e2e", base()).unwrap(),
        Selection {
            context: V4StreamContext::Ms640,
            style: TranscriptStyle::E2e,
            hint: None,
            head: PackHead::Rnnt,
        }
    );
    for q in [
        "future_context_ms=240",
        "future_context_ms=160&future_context_ms=640",
        "language=ru",
        "model_family=gigaam_v3",
        "model_precision=int8",
        "model_head=ctc",
        "transcript_style=unknown",
    ] {
        assert!(parse(q, base()).is_err(), "{q}");
    }
}

#[test]
fn test_v4_configure_confirm_before_audio_only_and_stop_distinct() {
    let stop = r#"{"type":"stop"}"#;
    assert_eq!(command(stop, base(), true).unwrap(), Command::Stop);
    let config = r#"{"type":"configure","sample_rate":16000,"protocol_version":"1.0","future_context_ms":320,"transcript_style":"raw"}"#;
    assert_eq!(command(config, base(), false).unwrap(), Command::Configure);
    for (field, expected) in [
        (r#""sample_rate":48000"#, "invalid_sample_rate"),
        (r#""future_context_ms":640"#, "configuration_locked"),
        (r#""diarization":true"#, "unsupported_option"),
        (r#""language":"ru""#, "invalid_configure"),
        (
            r#""protocol_version":"2.0""#,
            "unsupported_protocol_version",
        ),
        (r#""endpoint_mode":"auto""#, "unsupported_option"),
    ] {
        let body = format!(r#"{{"type":"configure",{field}}}"#);
        let code = command(&body, base(), false).err().map(|error| error.code);
        assert_eq!(code, Some(expected), "{body}");
    }
    assert_eq!(
        command(r#"{"type":"configure"}"#, base(), true)
            .unwrap_err()
            .code,
        "configure_too_late"
    );
}

#[test]
fn test_v4_native_subprotocol_requires_exact_offer() {
    use axum::http::header::SEC_WEBSOCKET_PROTOCOL;
    let mut headers = HeaderMap::new();
    assert!(!native_protocol_requested(&headers));
    let old = "gigastt-native-v4-old".parse().unwrap();
    headers.insert(SEC_WEBSOCKET_PROTOCOL, old);
    assert!(!native_protocol_requested(&headers));
    let offer = "legacy, gigastt-native-v4".parse().unwrap();
    headers.append(SEC_WEBSOCKET_PROTOCOL, offer);
    assert!(native_protocol_requested(&headers));
}

fn token(id: usize, frame: usize) -> Vec<V4Token> {
    vec![V4Token {
        id,
        frame,
        confidence: 0.9,
    }]
}

#[test]
fn test_v4_native_publication_keeps_cumulative_envelope_and_exact_new_delta() {
    let mut a = Snapshot::new(TranscriptStyle::Raw);
    let mut publish = |n, text: &str, words, tokens| {
        assert_eq!(a.started(), n > 1);
        let final_packet = n == 3;
        let packet = V4StreamingPacket {
            raw: Some(V4StreamingDelta {
                text: text.into(),
                words,
                tokens,
            }),
            e2e: None,
            samples: n * 160,
            encoded_frames: n,
            finished: final_packet,
        };
        let message = a.publication(packet, final_packet, None).unwrap();
        message.map(|s| serde_json::from_str::<serde_json::Value>(&s).unwrap())
    };
    assert!(publish(1, "", vec![], vec![]).is_none());
    let word = WordInfo::new("да", 0.0, 0.04, 0.9, None);
    let message = publish(2, "да", vec![word.clone()], token(23, 0)).unwrap();
    assert_eq!(message["text"], "да");
    assert_eq!(message["committed"], "да");
    assert_eq!(message["tentative"], "");
    assert_eq!(message["native_delta"]["packet_one_based"], 2);
    assert_eq!(message["native_delta"]["tokens"][0]["id"], 23);
    assert!(message.get("speech_final").is_none());
    let message = publish(3, " да", vec![word], vec![]).unwrap();
    assert_eq!(message["type"], "final");
    assert_eq!(message["text"], "да да");
    assert_eq!(message["native_delta"]["text"], " да");
    assert_eq!(message["endpoint_reason"], "stop");
    assert_eq!(message["words"].as_array().unwrap().len(), 2);
}

#[test]
fn test_native_snapshot_serializes_evidence_confidence_for_word_token_only_and_stop() {
    let mut snapshot = Snapshot::new(TranscriptStyle::Raw);
    let mut publish = |words, tokens, confidence, finished| {
        let packet = V4StreamingPacket {
            raw: Some(V4StreamingDelta {
                text: String::new(),
                words,
                tokens,
            }),
            e2e: None,
            samples: 64_000,
            encoded_frames: 100,
            finished,
        };
        let message = snapshot
            .publication(packet, finished, confidence)
            .unwrap()
            .unwrap();
        serde_json::from_str::<serde_json::Value>(&message).unwrap()
    };
    // Two differently weighted word scores make fallback to displayed spans observable.
    let words = vec![
        WordInfo::new("alphat", 1.32, 1.76, 1.0, None),
        WordInfo::new("betax", 1.80, 2.0, 0.5, None),
    ];
    let scored = publish(words, vec![], Some(0.8), false);
    let token_only = publish(vec![], token(6, 50), Some(0.8), false);
    let stop = publish(Vec::new(), Vec::new(), Some(0.8), true);
    check_snapshots([scored, token_only, stop]);
}

fn check_snapshots(messages: [serde_json::Value; 3]) {
    use serde_json::json;
    let words = json!([
        {"word":"alphat", "start":1.32, "end":1.76, "confidence":1.0},
        {"word":"betax", "start":1.8, "end":2.0, "confidence":0.5}
    ]);
    let deltas = [
        (words.clone(), json!([])),
        (json!([]), json!([{"id":6,"frame":50,"confidence":0.9}])),
        (json!([]), json!([])),
    ];
    for (i, (mut msg, (new_words, tokens))) in messages.into_iter().zip(deltas).enumerate() {
        assert!(msg["timestamp"].take().is_number());
        let mut expected = json!({
            "type":"partial", "is_final":false, "confidence":0.8, "words":words, "timestamp":null,
            "text":"", "committed":"", "tentative":"",
            "native_delta":{"packet_one_based":i+1, "samples":64000, "encoded_frames":100,
                            "text":"", "words":new_words, "tokens":tokens}
        });
        if i == 2 {
            expected["type"] = json!("final");
            expected["is_final"] = json!(true);
            expected["speech_final"] = json!(true);
            expected["endpoint_reason"] = json!("stop");
        }
        assert_eq!(msg, expected);
    }
}

#[tokio::test]
async fn test_v4_native_cancel_does_not_release_active_worker_reservation() {
    let capacity = Arc::new(Semaphore::new(1));
    let permit = capacity.clone().acquire_owned().await.unwrap();
    let (started, wait) = tokio::sync::oneshot::channel();
    let (release, done) = std::sync::mpsc::channel();
    let worker = tokio::task::spawn_blocking(move || {
        started.send(()).unwrap();
        done.recv().unwrap();
        drop(permit)
    });
    wait.await.unwrap();
    let shutdown = CancellationToken::new();
    let closed = CancellationToken::new();
    let abort = Arc::new(AtomicBool::new(false));
    closed.cancel();
    let control = StreamControl {
        partial: (),
        abort: &abort,
        shutdown: &shutdown,
        disconnected: &closed,
        deadline: tokio::time::Instant::now() + Duration::from_secs(1),
        timeout_secs: 0,
    };
    let reason = await_decode(worker, &control).await.unwrap_err();
    assert_eq!(reason, StreamAbort::Cancelled);
    assert!(abort.load(Ordering::Relaxed));
    assert_eq!(capacity.available_permits(), 0);
    release.send(()).unwrap();
    let acquired = tokio::time::timeout(Duration::from_secs(1), capacity.acquire()).await;
    assert!(acquired.unwrap().is_ok());
}

#[tokio::test]
async fn test_v4_native_stalled_writer_is_bounded() {
    let mut stalled = futures_util::sink::unfold((), |(), _: Message| std::future::pending());
    let ping = Message::Ping(Vec::new().into());
    let result = send_within(&mut stalled, ping, Duration::from_millis(1)).await;
    assert!(result.unwrap_err().is::<tokio::time::error::Elapsed>());
}

#[test]
fn test_multilingual_wire_hint_is_explicit_typed_and_cannot_change_live_state() {
    let default = Selection {
        hint: Some(LanguageHint::default()),
        ..base()
    };
    assert_eq!(parse("", default).unwrap().hint, default.hint);
    let kk = parse(
        "model_family=gigaam_multilingual_v2&language_hint=kz&future_context_ms=640",
        default,
    )
    .unwrap();
    assert_eq!(
        kk.hint.unwrap().as_vector(),
        "kk".parse::<LanguageHint>().unwrap().as_vector()
    );
    assert_eq!(kk.protocol_version(), "1.5");
    assert_eq!(base().protocol_version(), "1.4");
    for query in [
        "language_hint=xx",
        "language_hint=ru&language_hint=en",
        "model_family=gigaam_v4",
        "model_head=ctc",
        "language=ru",
    ] {
        assert!(parse(query, default).is_err());
    }
    assert!(parse("language_hint=ru", base()).is_err());
    check_live_hint(kk);
}
fn check_live_hint(kk: Selection) {
    let config = r#"{"type":"configure","language_hint":"kk","protocol_version":"1.5"}"#;
    assert!(command(config, kk, false).is_ok());
    assert!(command(r#"{"type":"configure","language_hint":"kk-kz"}"#, kk, false).is_ok());
    assert!(command(r#"{"type":"configure","language_hint":"en"}"#, kk, false).is_err());
    assert!(command(r#"{"type":"configure","language_hint":"kk"}"#, kk, true).is_err());
    let v15 = r#"{"type":"configure","protocol_version":"1.5"}"#;
    assert!(command(v15, base(), false).is_err());
    assert!(command(r#"{"type":"stop"}"#, kk, true).is_ok());
}

#[test]
fn test_v4_native_ctc_selector_is_explicit_and_cannot_choose_rnnt() {
    let ctc = Selection {
        head: PackHead::Ctc,
        ..base()
    };
    let query = "model_head=ctc&model_family=gigaam_v4&model_precision=fp32";
    assert!(parse(query, ctc).is_ok());
    assert!(parse("model_head=rnnt", ctc).is_err());
    assert!(parse("model_head=ctc", base()).is_err());
}
