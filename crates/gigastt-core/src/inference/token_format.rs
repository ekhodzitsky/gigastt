//! Token → word formatting and long-form chunk stitch.
//!
//! Split out of [`super::engine`] so formatting and stitch policy are
//! unit-testable without a loaded model — they depend only on the
//! [`Tokenizer`] / [`WordInfo`], not on any ONNX session.

use super::SECONDS_PER_FRAME;
use super::decode;
use super::tokenizer::{self, Tokenizer};
use crate::transcript::WordInfo;

mod stitch;
#[cfg(test)]
pub(crate) use stitch::stitch_chunk_words;
pub(crate) use stitch::stitch_chunk_words_retained;

/// Actual overlap in absolute seconds, including end-anchored trailing windows.
/// Without overlap, both bounds are the new window start.
pub(crate) fn overlap_seconds(
    prev_end_sample: usize,
    start_sample: usize,
) -> std::ops::RangeInclusive<f64> {
    start_sample as f64 / 16_000.0..=prev_end_sample.max(start_sample) as f64 / 16_000.0
}

/// Groups RNN-T decoded tokens into words at BPE word boundaries (`▁`).
///
/// Split out of `Engine` so the formatting logic is unit-testable without a
/// loaded model — it depends only on the [`Tokenizer`], not on any ONNX
/// session.
pub(crate) struct TokenFormatter;

#[derive(Default)]
struct PendingWord {
    text: String,
    first: usize,
    last: usize,
    confidences: Vec<f32>,
}

impl PendingWord {
    fn push(&mut self, text: &str, token: &decode::TokenInfo) {
        if self.text.is_empty() {
            self.first = token.frame_index;
        }
        self.text.push_str(text);
        self.last = token.frame_index;
        self.confidences.push(token.confidence);
    }

    fn flush(&mut self, words: &mut Vec<WordInfo>, frame_offset: usize) {
        if self.text.is_empty() {
            return;
        }
        // Only tokens with text contribute a frame and a confidence sample.
        words.push(WordInfo {
            word: std::mem::take(&mut self.text),
            start: (self.first + frame_offset) as f64 * SECONDS_PER_FRAME,
            end: (self.last + frame_offset) as f64 * SECONDS_PER_FRAME,
            confidence: self.confidences.iter().sum::<f32>() / self.confidences.len() as f32,
            speaker: None,
        });
        self.confidences.clear();
    }
}

impl TokenFormatter {
    /// Group `tokens` into words. `frame_offset` shifts per-token frame indices
    /// into absolute stream time; word confidence is the mean over the word's
    /// constituent BPE tokens.
    pub(crate) fn tokens_to_words(
        tokenizer: &Tokenizer,
        tokens: &[decode::TokenInfo],
        frame_offset: usize,
    ) -> Vec<WordInfo> {
        let mut words = Vec::new();
        let mut pending = PendingWord::default();
        for token in tokens {
            let text = tokenizer.token_text(token.token_id);
            let body = if let Some(body) = text.strip_prefix(tokenizer::WORD_BOUNDARY) {
                pending.flush(&mut words, frame_offset);
                body
            } else {
                text
            };
            if !body.is_empty() {
                pending.push(body, token);
            }
        }
        pending.flush(&mut words, frame_offset);
        words
    }
}

#[cfg(test)]
mod tests;
