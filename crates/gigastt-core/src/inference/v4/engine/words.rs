use super::super::group_word_spans;
use super::{AnyResult, Range, V4FrameGrid, V4Token, WordInfo};
use anyhow::ensure;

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
        let confidence = tokens[span.clone()]
            .iter()
            .map(|t| t.confidence)
            .sum::<f64>()
            / span.len() as f64;
        words.push(WordInfo::new(
            word.text,
            word.start,
            word.end,
            confidence as f32,
            None,
        ));
        spans.push(span);
    }
    Ok((words, spans))
}
