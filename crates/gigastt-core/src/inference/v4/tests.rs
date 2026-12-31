use super::*;
use crate::sha256::{Sha256, hex_lower};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn digest(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hex_lower(&hash.finalize())
}

pub(super) fn verified(path: &Path, expected: &str) -> Vec<u8> {
    let raw = fs::read(path).unwrap();
    assert_eq!(digest(&raw), expected, "oracle fixture hash mismatch");
    raw
}

pub(super) fn verified_json(path: &Path, expected: &str) -> Value {
    serde_json::from_slice(&verified(path, expected)).unwrap()
}

pub(super) fn fixture_path(key: &str, reason: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).expect(reason))
}

pub(super) fn number(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

#[test]
fn test_v4_grid_distinguishes_physical_and_valid_lengths() {
    let grid = V4FrameGrid::new(960, 641).unwrap();
    assert_eq!((grid.mel_frames(), grid.valid_mel_frames()), (5, 3));
    assert_eq!((grid.encoder_frames(), grid.valid_encoder_frames()), (2, 1));
    assert_eq!(grid.mel_frame_start_sample(4), Some(640));
    assert_eq!(grid.mel_frame_start_sample(5), None);
    assert_eq!(grid.frame_shift_seconds(), 641.0 / 16000.0);
    assert_eq!(grid.frame_bounds(0), Some((0.0, 641.0 / 16000.0)));
    assert_eq!(grid.frame_bounds(1), None);
    assert!(V4FrameGrid::new(640, 641).is_err());
    assert!(V4FrameGrid::new(640, 319).is_err());
}

#[test]
fn test_v4_grid_short_odd_and_subsampling_residues() {
    for (n, m, t) in [
        (320, 1, 1),
        (479, 1, 1),
        (480, 2, 1),
        (641, 3, 1),
        (800, 4, 1),
        (960, 5, 2),
        (16037, 99, 25),
    ] {
        let grid = V4FrameGrid::new(n, n).unwrap();
        assert_eq!((grid.mel_frames(), grid.valid_mel_frames()), (m, m));
        assert_eq!((grid.encoder_frames(), grid.valid_encoder_frames()), (t, t));
        let shift = grid.frame_shift_seconds();
        assert_eq!(shift, n as f64 / 16000.0 / t as f64);
        assert_eq!(grid.frame_bounds(t - 1).unwrap().1, t as f64 * shift);
    }
    for n in [0, 1, 319] {
        assert!(V4FrameGrid::new(n, n).is_err());
    }
}

#[test]
fn test_v4_word_grouping_preserves_bare_boundary_frame_and_unknown_piece() {
    let grid = V4FrameGrid::new(16037, 16037).unwrap();
    let pieces = ["▁", "hello", "<unk>", "▁", "мир"];
    let words = group_words(pieces.into_iter(), &[0, 1, 2, 7, 8], &grid).unwrap();
    assert_eq!(words.len(), 2);
    let shift = grid.frame_shift_seconds();
    let expected = |text: &str, start, end| V4WordTiming {
        text: text.into(),
        start,
        end,
    };
    assert_eq!(words[0], expected("hello<unk>", 0.0, 3.0 * shift));
    assert_eq!(words[1], expected("мир", 7.0 * shift, 9.0 * shift));
    assert!(group_words(["▁x"].into_iter(), &[25], &grid).is_err());
    assert!(group_words(["a", "b"].into_iter(), &[2, 1], &grid).is_err());
    assert!(group_words(["a"].into_iter(), &[0, 1], &grid).is_err());
}

#[test]
fn test_v4_tokenizer_rejects_invalid_non_model_bytes() {
    assert!(V4Tokenizer::from_bytes(TranscriptStyle::Raw, b"not sentencepiece").is_err());
}

fn fixtures(value: &Value, count: usize) -> &[Value] {
    let entries = value.as_array().unwrap();
    assert_eq!(entries.len(), count);
    entries
}

fn ids(value: &Value) -> Vec<usize> {
    // The fixture's signed -1 is outside the usize API. MAX must also be rejected.
    let id = |n: &Value| usize::try_from(n.as_i64().unwrap()).unwrap_or(usize::MAX);
    value.as_array().unwrap().iter().map(id).collect()
}

fn check_codec(t: &V4Tokenizer, case: &Value, failures: &mut Vec<Value>) {
    for p in fixtures(&case["pieces"], 1024) {
        let id = number(&p["id"]);
        let literal = p["piece"].as_str().unwrap();
        let piece = t.id_to_piece(id).unwrap();
        let reversible = piece == literal && t.piece_to_id(literal) == id;
        let text = t.decode(&[id]).unwrap();
        if !reversible || text != p["decoded"].as_str().unwrap() {
            failures.push(json!({
                "kind":"piece","id":id,"actual_piece":piece,"actual_decoded":text,"expected":p
            }));
        }
    }
    assert_eq!(t.piece_to_id("<definitely-not-a-piece>"), 0);
    for p in fixtures(&case["encode_cases"], 27) {
        let actual = t.encode(p["text"].as_str().unwrap()).unwrap();
        let decoded = t.decode(&actual).unwrap();
        if actual != ids(&p["ids"]) || decoded != p["decoded"].as_str().unwrap() {
            failures.push(
                json!({"kind":"encode","actual_ids":actual,"actual_decoded":decoded,"expected":p}),
            );
        }
    }
    for (key, count) in [("decode_cases", 10), ("context_decode_cases", 6144)] {
        for p in fixtures(&case[key], count) {
            let actual = t.decode(&ids(&p["ids"]));
            let matches = if p.get("error").is_some() {
                actual.is_err()
            } else {
                actual.as_deref().ok() == p["decoded"].as_str()
            };
            if !matches {
                failures.push(json!({"kind":key,"actual":actual.ok(),"expected":p}));
            }
        }
    }
}

fn check_timing(t: &V4Tokenizer, case: &Value, failures: &mut Vec<Value>) {
    for p in fixtures(&case["timing_cases"], 4) {
        let n = number(&p["samples"]);
        let grid = V4FrameGrid::new(n, n).unwrap();
        let tokens = ids(&p["token_ids"]);
        let frames = ids(&p["token_frames"]);
        let actual = t.words(&tokens, &frames, &grid).unwrap();
        let expected = p["words"].as_array().unwrap();
        let pass = grid.valid_encoder_frames() == number(&p["encoded_len"])
            && (grid.frame_shift_seconds() - p["frame_shift_seconds"].as_f64().unwrap()).abs()
                <= 1e-9
            && t.decode(&tokens).unwrap() == p["decoded"].as_str().unwrap()
            && actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(a, e)| {
                a.text == e["text"].as_str().unwrap()
                    && (a.start - e["start"].as_f64().unwrap()).abs() <= 1e-9
                    && (a.end - e["end"].as_f64().unwrap()).abs() <= 1e-9
            });
        if !pass {
            let words: Vec<_> = actual
                .iter()
                .map(|w| json!({"text":w.text,"start":w.start,"end":w.end}))
                .collect();
            failures.push(json!({"kind":"timing","actual_words":words,"expected":p}));
        }
    }
}

fn tokenizer_result(pack: &QualifiedV4Pack, style: TranscriptStyle, case: &Value) -> Value {
    let t = V4Tokenizer::from_pack(pack, style).unwrap();
    assert_eq!(t.style(), style);
    assert_eq!(t.piece_count(), 1024);
    assert_eq!(t.unknown_id(), 0);
    assert_eq!(t.blank_id(), 1024);
    assert!(t.id_to_piece(1024).is_err());
    assert!(t.id_to_piece(usize::MAX).is_err());
    let mut failures = Vec::new();
    check_codec(&t, case, &mut failures);
    check_timing(&t, case, &mut failures);
    let count = |key: &str| case[key].as_array().unwrap().len();
    json!({
        "style":case["style"],"pieces":count("pieces"),"encodes":count("encode_cases"),
        "decode_cases":count("decode_cases"),"context_decode_cases":count("context_decode_cases"),
        "timing_cases":count("timing_cases"),"pass":failures.is_empty(),"failures":failures
    })
}

/// Explicit model-free tokenizer parity against the pinned author fixture run.
/// The generated references remain local; only the reusable test logic is tracked.
#[test]
#[ignore = "requires pinned local author tokenizer fixtures and verified v4 pack; no inference"]
fn test_v4_pinned_author_tokenizer_parity() {
    let root = fixture_path("GIGASTT_V4_REFERENCE_DIR", "local reference directory");
    let dir = fixture_path("GIGASTT_QUALIFIED_V4_PACK_DIR", "verified local pack");
    let pack = QualifiedV4Pack::load(&dir).unwrap();
    let token_manifest = verified_json(
        &root.join("reference/tokenizer-fixtures.json"),
        "2ddcbaa48053604786a6726e05967a9be235c0948efad9cb08a29997c0a9697f",
    );
    let results: Vec<_> = [TranscriptStyle::Raw, TranscriptStyle::E2e]
        .into_iter()
        .zip(fixtures(&token_manifest["styles"], 2))
        .map(|(style, case)| tokenizer_result(&pack, style, case))
        .collect();
    let report = serde_json::to_string(&results).unwrap();
    println!("V4_TOKEN_PARITY {report}");
    assert!(results.iter().all(|x| x["pass"] == true));
}

fn check_multilingual_pieces(t: &V4Tokenizer, reference: &Value, pieces: usize) {
    let style = t.style();
    let space = reference["literal_space_piece"].as_u64().unwrap() as usize;
    let entries = fixtures(&reference["all_id_decode_contexts"], pieces);
    for (id, entry) in entries.iter().enumerate() {
        assert_eq!(entry["id"], id);
        let piece = entry["piece"].as_str().unwrap();
        assert_eq!(t.id_to_piece(id).unwrap(), piece);
        assert_eq!(t.piece_to_id(piece), id);
        for (ids, context) in [
            (&[id][..], "alone"),
            (&[space, id], "after_literal_space"),
            (&[id, space], "before_literal_space"),
            (&[0, id], "after_unknown"),
            (&[id, 0], "before_unknown"),
        ] {
            let actual = t.decode(ids).unwrap();
            let expected = entry[context].as_str().unwrap();
            assert_eq!(actual, expected, "{style:?}: {id} {context}");
        }
    }
    assert!(t.decode(&[pieces]).is_err());
    assert!(t.decode(&[pieces + 1]).is_err());
    assert!(t.id_to_piece(pieces).is_err());
}

fn check_multilingual_tokenizer(dir: &Path, reference: &Value, style: TranscriptStyle) {
    let (pieces, user_defined) = match style {
        TranscriptStyle::Raw => (2026, 2),
        TranscriptStyle::E2e => (4026, 29),
    };
    let style_ref = &reference["tokenizers"][style.as_str()];
    let path = dir.join(format!("hf/{}_tokenizer.model", style.as_str()));
    let bytes = verified(&path, style_ref["metadata"]["sha256"].as_str().unwrap());
    let tokenizer = V4Tokenizer::from_profile(style, &bytes, pieces, user_defined).unwrap();
    check_multilingual_pieces(&tokenizer, style_ref, pieces);
    for test in style_ref["unicode_encode_probes"].as_array().unwrap() {
        let text = test["text"].as_str().unwrap();
        let ids: Vec<usize> = serde_json::from_value(test["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), ids, "{style:?}: {text:?}");
        let expected = test["decoded"].as_str().unwrap();
        assert_eq!(tokenizer.decode(&ids).unwrap(), expected);
    }
}

#[test]
#[ignore = "requires the frozen tokenizer and language metadata fixtures, no inference"]
fn test_multilingual_sentencepiece_and_language_reference() {
    let dir = fixture_path("GIGASTT_MULTILINGUAL_REFERENCE_DIR", "reference directory");
    let read =
        |name: &str| serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap();
    let reference = read("tokenizer-reference.json");
    for style in [TranscriptStyle::Raw, TranscriptStyle::E2e] {
        check_multilingual_tokenizer(&dir, &reference, style);
    }
    let reference = read("parity/language-map.json");
    for (tag, fields) in reference["probes"].as_object().unwrap() {
        let hint: LanguageHint = if tag == "<omitted>" {
            LanguageHint::default()
        } else {
            tag.parse().unwrap()
        };
        let vector = hint.as_vector().map(f32::to_le_bytes);
        let expected = fields["sha256"].as_str().unwrap();
        assert_eq!(digest(vector.as_flattened()), expected, "{tag}");
    }
}
