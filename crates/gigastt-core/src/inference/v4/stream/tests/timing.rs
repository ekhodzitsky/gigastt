//! Synthetic Multilingual-v2 timing tests. A frame can carry both a word's
//! last piece and a bare delimiter that opens the next word.
use super::*;
use crate::protocol::native_v4 as wire;
use serde_json::{Value, json, to_value};
use std::collections::VecDeque;

const PROFILE: StreamProfile = StreamProfile::Multilingual;
const RAW: TranscriptStyle = TranscriptStyle::Raw;
const PIECES: &[&str] = &[
    "<unk>", "▁alpha", "t", "▁", "beta", "x", "▁gamma", "▁beta", "-",
];
const SHARED: &[(usize, usize)] = &[(33, 1), (43, 2), (43, 3), (45, 4), (49, 5), (50, 6)];

fn scripted_head(style: TranscriptStyle, tape: &[(usize, usize)]) -> StreamHead {
    let blank = PROFILE.blank(style);
    let proto = tokenizer_proto(blank, PIECES);
    let pending = Mutex::new(VecDeque::from(tape.to_vec()));
    StreamHead::Rnnt(Box::new(Head {
        tokenizer: V4Tokenizer::from_profile(style, &proto, blank, 0).unwrap(),
        predictor: Box::new(Mock(|_: &[Tensor]| Ok(predictor_output([0.; 3])))),
        joiner: Box::new(Mock(move |inputs: &[Tensor]| {
            let classes = blank + 1;
            let frames = &floats(&inputs[0])[..8];
            let mut scores = vec![-120.0; 8 * classes];
            for row in scores.chunks_exact_mut(classes) {
                row[blank] = -0.1;
            }
            let mut pending = pending.lock();
            if let Some(&(frame, id)) = pending.front() {
                assert!(frames[0] <= (frame + 1) as f32, "passed a scripted token");
                if let Some(row) = frames.iter().position(|&value| value == (frame + 1) as f32) {
                    scores[row * classes + blank] = -120.0;
                    scores[row * classes + id] = if id == 3 { -0.4 } else { -0.1 };
                    pending.pop_front();
                }
            }
            Ok(vec![f32_tensor(&[1, 8, 1, classes], scores).unwrap()])
        })),
    }))
}

// The joiner reads one-based absolute frame numbers from the first channel.
fn numbered_frames(channels: usize, position: usize, frames: usize) -> Vec<f32> {
    let mut data = vec![0.0; channels * frames];
    for (index, value) in data.iter_mut().take(frames).enumerate() {
        *value = (position + index + 1) as f32;
    }
    data
}

fn raw_state() -> HeadState {
    HeadState::new(PROFILE, RAW, WordStartAttribution::MultilingualRawLexical)
}

fn advance(
    state: &mut HeadState,
    head: &StreamHead,
    until: usize,
    final_packet: bool,
) -> V4StreamingDelta {
    let offset = state.frame_offset();
    let valid = until - offset;
    let channels = PROFILE.channels();
    let encoded = Encoded {
        data: numbered_frames(channels, offset, valid),
        physical: valid,
        valid,
        channels,
    };
    let block = Block {
        profile: PROFILE,
        encoded: Some(&encoded),
        final_samples: final_packet.then_some(until * 640),
        cancel: None,
    };
    state.advance(head, RAW, &block).unwrap()
}

fn wire_delta(
    packet: usize,
    frames: usize,
    samples: usize,
    delta: V4StreamingDelta,
) -> wire::Delta {
    wire::Delta {
        packet_one_based: packet,
        samples,
        encoded_frames: frames,
        text: delta.text,
        words: delta.words,
        tokens: delta
            .tokens
            .into_iter()
            .map(|token| wire::Token {
                id: token.id,
                frame: token.frame,
                confidence: token.confidence,
            })
            .collect(),
    }
}

fn confidence_bits(value: &Value) -> Option<u32> {
    value["confidence"]
        .as_f64()
        .map(|score| (score as f32).to_bits())
}

#[derive(Default)]
struct History {
    text: String,
    words: Vec<WordInfo>,
    evidence: Vec<WordInfo>,
}

impl History {
    fn snapshot(&mut self, delta: &wire::Delta, stop: bool, confidence: Option<f32>) -> Value {
        self.text.push_str(&delta.text);
        self.words.extend_from_slice(&delta.words);
        self.evidence
            .extend(delta.words.iter().cloned().map(|mut word| {
                if word.word == "betax" {
                    word.start = 1.72;
                }
                word
            }));
        let delivery = wire::Transcript::with_evidence_confidence(
            &self.text,
            &self.words,
            delta,
            stop,
            confidence,
        );
        let actual = to_value(delivery).unwrap();
        let score = |words: &[WordInfo]| {
            let transcript = wire::Transcript::new(&self.text, words, delta, stop);
            confidence_bits(&to_value(transcript).unwrap())
        };
        let expected = score(&self.evidence);
        let packet = delta.packet_one_based;
        assert_eq!(confidence_bits(&actual), expected, "packet {packet}");
        if packet >= 15 {
            assert_ne!(score(&self.words), expected);
        }
        actual
    }
}

fn snapshots() -> Vec<Value> {
    // Preserve the archived publication pattern including token-only snapshots.
    let mut tape = SHARED.to_vec();
    tape.extend([
        (56, 5),
        (60, 5),
        (66, 1),
        (70, 5),
        (75, 6),
        (77, 5),
        (81, 1),
        (83, 5),
        (89, 5),
    ]);
    let head = scripted_head(RAW, &tape);
    let mut state = raw_state();
    let mut history = History::default();
    let mut packets = Vec::new();
    for (packet, frames, samples, stop) in [
        (11, 40, 28_160, false),
        (13, 48, 33_280, false),
        (15, 56, 38_400, false),
        (17, 64, 43_520, false),
        (19, 72, 48_640, false),
        (21, 80, 53_760, false),
        (23, 88, 58_880, false),
        (25, 96, 64_000, false),
        (26, 100, 64_000, true),
    ] {
        let delta = advance(&mut state, &head, frames, stop);
        let wire = wire_delta(packet, frames, samples, delta);
        let confidence = state.evidence_confidence.as_ref().unwrap().mean();
        packets.push(history.snapshot(&wire, stop, confidence));
    }
    packets
}

pub(super) fn test_multilingual_raw_native_corrects_wire_onset_and_preserves_confidence() {
    let packets = snapshots();
    assert!(packets[0].get("confidence").is_none());
    assert_eq!(packets[1]["words"][0]["word"], "alphat");
    assert_eq!(packets[1]["words"][0]["end"], 1.76);
    let betax = &packets[2]["words"][1];
    assert_eq!(betax["word"], "betax");
    assert_eq!(betax["start"], 1.80);
    assert_eq!(betax["end"], 2.0);
    assert_eq!(betax, &packets[2]["native_delta"]["words"][0]);
    for packet in &packets[3..] {
        assert_eq!(betax, &packet["words"][1]);
    }
    for index in [3, 7] {
        let delta = &packets[index]["native_delta"];
        assert_eq!(
            packets[index - 1]["confidence"],
            packets[index]["confidence"]
        );
        assert_eq!(delta["words"], json!([]));
        assert!(!delta["tokens"].as_array().unwrap().is_empty());
    }
    let stop = &packets[8];
    assert_eq!(stop["type"], "final");
    assert_eq!(stop["endpoint_reason"], "stop");
    assert_eq!(stop["native_delta"]["samples"], 64_000);
    assert_eq!(stop["words"].as_array().unwrap().len(), 6);
    assert_eq!(stop["native_delta"]["words"].as_array().unwrap().len(), 1);
}

pub(super) fn test_multilingual_raw_native_preserves_nonshared_and_genuine_lexical_starts() {
    let check = |boundary: &[(usize, usize)], word: &str| {
        let tape = [&[(33, 1)][..], boundary, &[(49, 5), (50, 6)]].concat();
        let head = scripted_head(RAW, &tape);
        let delta = advance(&mut raw_state(), &head, 51, false);
        assert_eq!(delta.words.len(), 2);
        assert_eq!(delta.words[1].word, word);
        assert_eq!((delta.words[1].start, delta.words[1].end), (1.72, 2.0));
    };
    // A bare delimiter already has its own frame.
    check(&[(42, 2), (43, 3), (45, 4)], "betax");
    // Lexical pieces of adjacent words actually share a frame.
    check(&[(43, 2), (43, 3), (43, 4)], "betax");
    // A joined boundary/lexical piece is also real lexical evidence.
    check(&[(43, 2), (43, 7)], "betax");
    // Punctuation alone does not distinguish lexical timing.
    check(&[(43, 2), (43, 3), (45, 8)], "-x");
    check(&[(43, 8), (43, 3), (45, 4)], "betax");
}

fn session(styles: V4StreamingStyles) -> MultilingualV2StreamingSession {
    let mut shared = finished_replay_engine();
    shared.front = Box::new(Mock(|inputs: &[Tensor]| Ok(front_output(inputs, 1024, 0.))));
    shared.step = Box::new(Mock(|inputs: &[Tensor]| {
        let physical = inputs[0].shape().dims()[1];
        let encoded = numbered_frames(1024, i64_value(&inputs[3]), physical);
        Ok(step_output(inputs, 1024, encoded, 6))
    }));
    shared.raw = scripted_head(RAW, SHARED);
    shared.e2e = scripted_head(TranscriptStyle::E2e, SHARED);
    let engine = MultilingualV2StreamingEngine {
        shared: Arc::new(shared),
    };
    engine
        .start_session(V4StreamContext::Ms160, styles, "ru".parse().unwrap())
        .unwrap()
}

fn push_silence(session: &mut MultilingualV2StreamingSession, samples: usize) -> V4StreamingPacket {
    session.push_pcm(&vec![0.0; samples], false, None).unwrap()
}

fn initial_words(session: &mut MultilingualV2StreamingSession) -> Vec<WordInfo> {
    let first = push_silence(session, 16_000);
    assert!(first.raw.unwrap().words.is_empty());
    assert!(session.raw_evidence_confidence().is_none());
    let first = push_silence(session, 12_320).raw.unwrap();
    assert_eq!(first.words.len(), 1);
    assert_eq!(
        session.raw_evidence_confidence(),
        Some(first.words[0].confidence)
    );
    assert_eq!((first.words[0].start, first.words[0].end), (1.32, 1.76));

    let second = push_silence(session, 5_120);
    let raw = second.raw.unwrap();
    let e2e = second.e2e.unwrap();
    assert_eq!(raw.text, e2e.text);
    assert_eq!(raw.words.len(), 1);
    assert_eq!(e2e.words.len(), 1);
    assert_eq!(raw.words[0].word, "betax");
    assert_eq!(raw.words[0].confidence, e2e.words[0].confidence);
    assert_eq!(raw.words[0].end, e2e.words[0].end);
    assert!((raw.words[0].start - 1.80).abs() < 1e-12);
    assert_eq!(e2e.words[0].start, 1.72);
    assert!(
        raw.tokens
            .iter()
            .any(|token| token.frame == 45 && token.id == 4)
    );

    let mut expected = first.words;
    expected.extend(raw.words);
    expected
}

pub(super) fn test_multilingual_public_native_timing_publishes_once_with_context_and_reset() {
    let mut both = session(V4StreamingStyles::Both);
    let mut expected = initial_words(&mut both);
    let stop = both.flush(None).unwrap();
    assert!(stop.finished);
    assert_eq!(stop.samples, 33_440);
    let final_raw = stop.raw.unwrap();
    assert_eq!(final_raw.words.len(), 1);
    assert_eq!(final_raw.words[0].word, "gamma");
    let stop_confidence = both.raw_evidence_confidence();
    assert!(stop_confidence.is_some());
    assert!(both.flush(None).unwrap().raw.unwrap().words.is_empty());
    assert_eq!(both.raw_evidence_confidence(), stop_confidence);
    expected.extend(final_raw.words);

    let mut other = session(V4StreamingStyles::Raw);
    let mut alternate = Vec::new();
    for chunk in [8_000, 8_000, 6_160, 11_280] {
        let packet = push_silence(&mut other, chunk);
        alternate.extend(packet.raw.unwrap().words);
    }
    alternate.extend(other.flush(None).unwrap().raw.unwrap().words);
    assert_eq!(to_value(alternate).unwrap(), to_value(expected).unwrap());

    both.set_language("en".parse().unwrap()).unwrap();
    let raw = both.inner.state.as_ref().unwrap().raw.as_ref().unwrap();
    assert!(raw.tokens.is_empty());
    assert_eq!(raw.published_words, 0);
    assert!(both.raw_evidence_confidence().is_none());
}

pub(super) fn test_multilingual_raw_native_keeps_original_when_eof_precedes_lexical_onset() {
    let head = scripted_head(RAW, &SHARED[..5]);
    let mut state = raw_state();
    let partial = advance(&mut state, &head, 50, false);
    assert_eq!(partial.words.len(), 1);

    // A projected onset after the clipped EOF must retain the original start.
    let eof = Block {
        profile: PROFILE,
        encoded: None,
        final_samples: Some(28_640),
        cancel: None,
    };
    let final_delta = state.advance(&head, RAW, &eof).unwrap();
    assert_eq!(final_delta.words.len(), 1);
    let word = &final_delta.words[0];
    assert_eq!(word.word, "betax");
    assert_eq!((word.start, word.end), (1.72, 1.79));
}
