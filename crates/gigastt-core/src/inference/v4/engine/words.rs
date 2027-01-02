use super::super::group_word_spans;
use super::{AnyResult, Range, V4FrameGrid, V4Token, WordInfo};
use crate::wordpiece::unicode::is_unicode_punctuation;
use anyhow::ensure;

pub(in crate::inference::v4) fn word_confidence(tokens: &[V4Token]) -> f32 {
    let sum: f64 = tokens.iter().map(|token| token.confidence).sum();
    (sum / tokens.len() as f64) as f32
}

pub(super) fn rnnt_words(
    pieces: &[&str],
    tokens: &[V4Token],
    grid: &V4FrameGrid,
) -> AnyResult<(Vec<WordInfo>, Vec<Range<usize>>)> {
    ensure!(
        tokens.iter().all(|t| (0.0..=1.0).contains(&t.confidence)),
        "invalid v4 token confidence"
    );
    let frames: Vec<_> = tokens.iter().map(|t| t.frame).collect();
    let groups = group_word_spans(pieces.iter().copied(), &frames, grid)?;
    let mut words = Vec::with_capacity(groups.len());
    let mut spans = Vec::with_capacity(groups.len());
    for (word, span) in groups {
        let spoken = span
            .clone()
            .filter_map(|i| is_spoken_piece(pieces[i]).then_some(frames[i]));
        let (start, end) = speech_bounds(spoken, grid).unwrap_or((word.start, word.end));
        let confidence = word_confidence(&tokens[span.clone()]);
        words.push(WordInfo::new(word.text, start, end, confidence, None));
        spans.push(span);
    }
    Ok((words, spans))
}

pub(super) fn is_spoken_piece(piece: &str) -> bool {
    let text = piece.strip_prefix('▁').unwrap_or(piece).trim();
    text.chars().any(|ch| !is_unicode_punctuation(ch))
}

pub(super) fn speech_bounds(
    mut frames: impl Iterator<Item = usize>,
    grid: &V4FrameGrid,
) -> Option<(f64, f64)> {
    let first = frames.next()?;
    let end = frames.last().unwrap_or(first);
    Some((grid.frame_bounds(first)?.0, grid.frame_bounds(end)?.1))
}
