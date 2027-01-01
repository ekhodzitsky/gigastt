//! Tokenizer for the GigaAM v3 RNN-T heads: the plain `rnnt` char vocab and
//! the `e2e_rnnt` BPE vocab.

use anyhow::{Context, Result, ensure};
use std::path::Path;

/// BPE word-boundary marker (U+2581 "▁"). Tokens that begin a new word are
/// prefixed with it; decoding replaces it with a space. Single source of truth
/// so the encoder/decoder split logic and the decode step agree.
pub const WORD_BOUNDARY: char = '\u{2581}';

pub struct Tokenizer {
    tokens: Vec<String>,
    blank_id: usize,
}

fn vocab_token(line: &str) -> Option<String> {
    // Bare integer headers such as "1025" must not shift the token ids.
    if line.is_empty() || line.parse::<usize>().is_ok() {
        return None;
    }
    let token = match line.rsplit_once(['\t', ' ']) {
        Some((token, id)) if id.trim().parse::<usize>().is_ok() => token,
        _ => line,
    };
    Some(token.to_owned())
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read vocab file: {}", path.display()))?;

        let tokens: Vec<_> = content.lines().filter_map(vocab_token).collect();
        ensure!(
            !tokens.is_empty(),
            "Vocabulary file is empty: {}",
            path.display()
        );
        let tokenizer = Self::new(tokens);
        tracing::info!(
            "Loaded vocabulary: {} tokens, blank_id={}",
            tokenizer.tokens.len(),
            tokenizer.blank_id
        );
        Ok(tokenizer)
    }

    /// Build a tokenizer directly from an in-memory vocab list, without
    /// touching the filesystem or the INT8 model. Exposed under the private
    /// `__internals` feature (fuzzing, benchmarking) and in unit tests; it is
    /// not part of the stable public API. The blank token is located the same
    /// way [`Tokenizer::load`] does (`<blk>` if present, else the last index).
    #[cfg(any(test, feature = "__internals"))]
    pub fn from_tokens(tokens: Vec<String>) -> Self {
        Self::new(tokens)
    }

    fn new(tokens: Vec<String>) -> Self {
        let blank_id = tokens
            .iter()
            .position(|t| t == "<blk>")
            .unwrap_or_else(|| tokens.len().saturating_sub(1));
        Self { tokens, blank_id }
    }

    /// Construct a tiny synthetic tokenizer (Cyrillic letters, a couple of
    /// `▁`-prefixed word-boundary tokens, `<unk>`, and `<blk>`) for fuzzing /
    /// benchmarking the decode path with no model on disk. Exposed only under
    /// the private `__internals` feature.
    #[cfg(feature = "__internals")]
    pub fn synthetic() -> Self {
        let mut tokens: Vec<String> = Vec::new();
        for ch in 'а'..='я' {
            tokens.push(ch.to_string());
        }
        tokens.push("\u{2581}привет".to_string());
        tokens.push("\u{2581}мир".to_string());
        tokens.push("\u{2581}".to_string());
        tokens.push("<unk>".to_string());
        tokens.push("<blk>".to_string());
        Self::from_tokens(tokens)
    }

    pub fn blank_id(&self) -> usize {
        self.blank_id
    }

    /// Encode a hotword phrase into the token-id sequence the decoder would
    /// emit for it, using greedy longest-match over the vocabulary.
    ///
    /// Spaces (and a leading position) map to the `▁` word-boundary marker the
    /// same way [`Tokenizer::decode`] reverses it, so the encoding matches what
    /// the RNN-T head produces token-for-token. Works for both heads: the plain
    /// `rnnt` char vocab (single-codepoint tokens) and the `e2e_rnnt` BPE vocab
    /// (multi-codepoint `▁`-prefixed pieces).
    ///
    /// Returns `None` if any codepoint of the phrase can't be matched against
    /// the vocabulary (so an unrepresentable hotword is dropped rather than
    /// silently biasing toward a wrong sub-sequence). Special tokens (`<blk>`,
    /// `<unk>`) are never matched.
    pub(crate) fn encode_phrase(&self, phrase: &str) -> Option<Vec<usize>> {
        let phrase = phrase.trim();
        if phrase.is_empty() {
            return None;
        }
        let marked: String = std::iter::once(WORD_BOUNDARY)
            .chain(phrase.chars().map(|ch| {
                if ch.is_whitespace() {
                    WORD_BOUNDARY
                } else {
                    ch
                }
            }))
            .collect();
        let mut remaining = marked.as_str();
        let mut ids = Vec::new();
        while !remaining.is_empty() {
            if let Some((id, len)) = self.longest_prefix(remaining) {
                ids.push(id);
                remaining = &remaining[len..];
            } else {
                // A vocabulary without a bare boundary can still encode the word.
                remaining = remaining.strip_prefix(WORD_BOUNDARY)?;
            }
        }
        (!ids.is_empty()).then_some(ids)
    }

    fn longest_prefix(&self, text: &str) -> Option<(usize, usize)> {
        // All matching prefixes end on UTF-8 boundaries. Comparing byte lengths
        // preserves their order and strict comparison keeps the first id on ties.
        let mut best = None;
        let mut longest = 0;
        for id in 0..self.tokens.len() {
            let token = self.token_text(id);
            if token.len() > longest && text.starts_with(token) {
                longest = token.len();
                best = Some((id, longest));
            }
        }
        best
    }

    /// Get raw token text by id (returns empty string for out-of-range or special tokens).
    pub fn token_text(&self, id: usize) -> &str {
        if id >= self.tokens.len() {
            return "";
        }
        let t = &self.tokens[id];
        if t == "<blk>" || t == "<unk>" { "" } else { t }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    #[allow(dead_code, reason = "Whole-sequence decoding for tests")]
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut text = String::new();
        for &id in ids {
            if id == self.blank_id || id >= self.tokens.len() {
                continue;
            }
            let token = &self.tokens[id];
            if token == "<unk>" {
                continue;
            }
            text.push_str(token);
        }
        // Replace the word-boundary marker with a space, then trim.
        text.replace(WORD_BOUNDARY, " ").trim().to_string()
    }
}

#[cfg(test)]
mod tests;
