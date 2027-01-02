use super::{V4FrameGrid, V4Transcription, WordInfo, aggregate_confidence};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::ops::Range;

pub(in super::super) fn word_report(
    result: &V4Transcription,
    frames: &[usize],
) -> (Vec<Value>, Option<f32>) {
    assert_eq!(result.confidence, aggregate_confidence(&result.words));
    author_word_report(
        &result.words,
        &result.word_spans,
        (frames, |i| result.expected_spoken[i]),
        &result.grid,
    )
}

/// Compare the live word intervals before projecting groups onto the author timeline.
pub(in super::super) fn author_word_report(
    words: &[WordInfo],
    spans: &[Range<usize>],
    timing: (&[usize], impl Fn(usize) -> bool),
    grid: &V4FrameGrid,
) -> (Vec<Value>, Option<f32>) {
    let (frames, is_spoken) = timing;
    assert_eq!(words.len(), spans.len());
    let frame = |index: usize| grid.frame_bounds(frames[index]).unwrap();
    let mut groups = Vec::with_capacity(words.len());
    let mut author_words = words.to_vec();
    for (word, span) in author_words.iter_mut().zip(spans) {
        assert!(!span.is_empty());
        let start = frame(span.start).0;
        let end = frame(span.end - 1).1;
        let mut spoken = span.clone().filter(|&i| is_spoken(i));
        assert_eq!(
            word.start,
            spoken.clone().next().map_or(start, |i| frame(i).0)
        );
        assert_eq!(word.end, spoken.next_back().map_or(end, |i| frame(i).1));
        word.start = start;
        word.end = end;
        groups.push(json!({
            "text": word.word, "start": start, "end": end, "confidence": word.confidence,
            "speaker": word.speaker, "token_indices": span.clone().collect::<Vec<_>>(),
        }));
    }
    (groups, aggregate_confidence(&author_words))
}

pub(in super::super) fn reference_weighted_confidence(reference: &Value) -> Result<Option<f64>> {
    let refs = reference["author_word_confidence_groups"]
        .as_array()
        .context("missing confidence groups")?;
    if refs.is_empty() {
        Ok(None)
    } else {
        let mut weighted = 0.0;
        let mut weights = 0.0;
        for word in refs {
            let weight = word["end"].as_f64().context("word end")?
                - word["start"].as_f64().context("word start")?;
            weighted += weight * word["confidence"].as_f64().context("word confidence")?;
            weights += weight;
        }
        ensure!(weights > 0.0, "zero reference word durations");
        Ok(Some(weighted / weights))
    }
}

pub(in super::super) fn exact_full_context_archive(summary: &Value, archived: &Value) -> bool {
    let mut exact = ["features", "encoded"]
        .iter()
        .all(|key| summary[key]["sha256"] == archived[key]["sha256"]);
    for name in ["raw", "e2e"] {
        for key in [
            "text",
            "tokens",
            "token_frames",
            "confidence",
            "words",
            "style",
            "duration_s",
            "aggregate_confidence",
            "predictor_inputs",
            "joint_inputs",
            "predictor_calls",
            "joiner_calls",
            "joint_scored_rows",
            "valid_joint_rows",
        ] {
            exact &= summary[name][key] == archived[name][key];
        }
        for key in ["prediction", "h", "c", "log_probs"] {
            exact &=
                summary[name]["arrays"][key]["sha256"] == archived[name]["arrays"][key]["sha256"];
        }
    }
    exact
}

#[test]
fn test_rnnt_word_timing_uses_lexical_pieces() {
    let grid = V4FrameGrid::new(6400, 6400).unwrap();
    let pieces: Vec<_> = "▁« мир !» ▁ … ▁Да, 。 ▁$ ！ ▁ слово"
        .split_whitespace()
        .collect();
    let tokens = [0, 1, 4, 5, 6, 6, 7, 7, 8, 8, 9]
        .into_iter()
        .zip([0.25, 1.0, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        .enumerate()
        .map(|(id, (frame, confidence))| super::V4Token {
            id,
            frame,
            confidence,
        })
        .collect::<Vec<_>>();
    let (words, spans) = super::super::words::rnnt_words(&pieces, &tokens, &grid).unwrap();
    // Absolute sample boundaries, independent of the production frame conversion.
    let expected = [
        ("«мир!»", 640, 1280),
        ("…", 3200, 4480),
        ("Да,。", 3840, 4480),
        ("$！", 4480, 5120),
        ("слово", 5760, 6400),
    ];
    assert_eq!(spans, [0..3, 3..5, 5..7, 7..9, 9..11]);
    assert_eq!(words.len(), expected.len());
    for (word, (text, start, end)) in words.iter().zip(expected) {
        assert_eq!(word.word, text);
        assert_eq!(word.start, start as f64 / 16000.);
        assert_eq!(word.end, end as f64 / 16000.);
        assert_eq!(word.confidence, 0.5);
    }
}

#[test]
fn test_author_projection_rejects_incorrect_live_word_end() {
    let grid = V4FrameGrid::new(6400, 6400).unwrap();
    let (start, end) = grid.frame_bounds(1).unwrap();
    let author_end = grid.frame_bounds(4).unwrap().1;
    let valid = WordInfo::new("я!", start, end, 0.5, None);
    let span = 0..2;
    let spans = std::slice::from_ref(&span);
    let timing = (&[1, 4][..], |i| i == 0);
    let (groups, _) = author_word_report(std::slice::from_ref(&valid), spans, timing, &grid);
    assert_eq!(groups[0]["end"], author_end);
    let invalid = WordInfo::new("я!", start, author_end, 0.5, None);
    assert!(
        std::panic::catch_unwind(|| author_word_report(&[invalid], spans, timing, &grid)).is_err()
    );
}
