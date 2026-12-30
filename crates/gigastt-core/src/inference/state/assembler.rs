//! Assembly of stable prefixes, revisable words and endpoint segments.
use super::TranscriptAssembler;
use crate::transcript::{EndpointReason, TranscriptSegment, WordInfo, aggregate_confidence};
use std::ops::Range;

pub(super) fn append_words(text: &mut String, words: &[WordInfo]) {
    for word in words {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&word.word);
    }
}

pub(super) fn partial_segment(
    text: String,
    committed: String,
    words: Vec<WordInfo>,
    timestamp: f64,
) -> TranscriptSegment {
    TranscriptSegment {
        // The separator belongs to the tentative tail so concatenation
        // needs no trimming, and the committed bytes never change.
        tentative: text[committed.len()..].to_owned(),
        committed,
        text,
        confidence: aggregate_confidence(&words),
        words,
        is_final: false,
        speech_final: false,
        endpoint_reason: None,
        timestamp,
        truncated: false,
    }
}

impl TranscriptAssembler {
    /// Create a new, empty transcript assembler.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append new words to the **live** tail of the transcript.
    pub fn append(&mut self, new_words: Vec<WordInfo>) {
        append_words(&mut self.text, &new_words);
        self.words.extend(new_words);
    }

    /// Replace the **live** tail with a freshly decoded hypothesis.
    ///
    /// The sliding-window streaming path re-decodes its whole context window on
    /// every chunk, so it overwrites (rather than appends) the current tail.
    /// The committed (stable) prefix is left untouched.
    pub fn set_words(&mut self, words: Vec<WordInfo>) {
        self.text = words
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        self.words = words;
    }

    /// Move the live tail into the committed (stable) prefix without ending the
    /// utterance. Used when the encoder window slides: words that leave the
    /// re-decode context must not reappear, but the client must not see a
    /// `final` (that would mean "command complete" for voice assistants).
    pub fn commit_live(&mut self) {
        if self.words.is_empty() {
            return;
        }
        if !self.committed_text.is_empty() && !self.text.is_empty() {
            self.committed_text.push(' ');
        }
        self.committed_text.push_str(&self.text);
        self.committed_words.append(&mut self.words);
        self.text.clear();
    }

    /// The live (uncommitted) tail words, most recent window hypothesis.
    pub(crate) fn live_words(&self) -> &[WordInfo] {
        &self.words
    }

    /// Absolute end time (seconds) of the last committed word — the coverage
    /// boundary of the stable prefix. `None` when nothing is committed.
    pub(crate) fn committed_coverage_end(&self) -> Option<f64> {
        self.committed_words.last().map(|w| w.end)
    }

    /// The last committed word (stable-prefix boundary), if any.
    pub(crate) fn committed_last(&self) -> Option<&WordInfo> {
        self.committed_words.last()
    }

    fn committed_suffix(&self, window: Range<usize>) -> &[WordInfo] {
        let start = window.start as f64 / 16000.0;
        let end = window.end as f64 / 16000.0;
        let count = self
            .committed_words
            .iter()
            .rev()
            .take_while(|word| {
                word.start.is_finite()
                    && word.end.is_finite()
                    && word.start >= 0.0
                    && word.start <= word.end
                    && word.start >= start
                    && word.end <= end
            })
            .count();
        &self.committed_words[self.committed_words.len() - count..]
    }

    /// Match the entire committed suffix whose predicted intervals remain in
    /// this PCM window. This is a lexical reconciliation heuristic, not proof
    /// that re-decoded words describe the same acoustic occurrences. Leading
    /// words already rejected by time coverage may precede the match. Returns
    /// the full consumed prefix length, choosing the first eligible match.
    pub(crate) fn covered_committed_prefix_len(
        &self,
        raw: &[WordInfo],
        window: Range<usize>,
        context_boundary_s: f64,
    ) -> usize {
        let anchors = self.committed_suffix(window);
        let count = anchors.len();
        if count == 0 || raw.len() < count {
            return 0;
        }
        for offset in 0..=raw.len() - count {
            if anchors
                .iter()
                .zip(&raw[offset..])
                .all(|(old, new)| old.word == new.word)
            {
                return offset + count;
            }
            // Advance only across words rejected by the existing time-coverage
            // filter. A live or straddling word prevents any later match.
            if context_boundary_s <= 0.0 || raw[offset].end > context_boundary_s + f64::EPSILON {
                break;
            }
        }
        0
    }

    /// Move only the first `n` live words into the committed prefix
    /// (stable-prefix commit): words two consecutive window decodes agreed on.
    /// The rest of the tail stays live and revisable by the next decode.
    /// Returns how many words were committed.
    pub fn commit_prefix(&mut self, n: usize) -> usize {
        let n = n.min(self.words.len());
        if n == 0 {
            return 0;
        }
        let rest = self.words.split_off(n);
        append_words(&mut self.committed_text, &self.words);
        self.committed_words.append(&mut self.words);
        self.set_words(rest);
        n
    }

    /// Full utterance text (committed prefix + live tail).
    fn full_text(&self) -> String {
        if self.committed_text.is_empty() {
            self.text.clone()
        } else if self.text.is_empty() {
            self.committed_text.clone()
        } else {
            format!("{} {}", self.committed_text, self.text)
        }
    }

    /// Full utterance words (committed prefix + live tail).
    fn full_words(&self) -> Vec<WordInfo> {
        let mut out = Vec::with_capacity(self.committed_words.len() + self.words.len());
        out.extend_from_slice(&self.committed_words);
        out.extend_from_slice(&self.words);
        out
    }

    /// Build a **final** segment for a true utterance endpoint and reset.
    pub fn finalize(&mut self, timestamp: f64) -> TranscriptSegment {
        self.finalize_with_reason(timestamp, EndpointReason::Stop)
    }

    /// Build a **final** segment with an explicit endpoint reason and reset.
    pub fn finalize_with_reason(
        &mut self,
        timestamp: f64,
        reason: EndpointReason,
    ) -> TranscriptSegment {
        self.commit_live();
        let words = std::mem::take(&mut self.committed_words);
        let text = std::mem::take(&mut self.committed_text);
        let confidence = aggregate_confidence(&words);
        self.text.clear();
        self.words.clear();
        TranscriptSegment {
            committed: text.clone(),
            tentative: String::new(),
            text,
            words,
            is_final: true,
            speech_final: true,
            endpoint_reason: Some(reason),
            timestamp,
            confidence,
            truncated: false,
        }
    }

    /// Build a **partial** segment from committed + live without resetting.
    pub fn partial(&self, timestamp: f64) -> TranscriptSegment {
        partial_segment(
            self.full_text(),
            self.committed_text.clone(),
            self.full_words(),
            timestamp,
        )
    }

    /// True if neither the committed prefix nor the live tail has words.
    pub fn is_empty(&self) -> bool {
        self.committed_text.is_empty() && self.text.is_empty()
    }

    /// Number of words in the live (uncommitted) tail — used for
    /// decoded/suppressed/replaced/committed streaming diagnostics.
    pub(crate) fn live_word_count(&self) -> usize {
        self.words.len()
    }
}
