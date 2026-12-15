//! Caption wrapping and natural transcript boundaries share a public segment format.
use super::{Segment, WordInfo};
use std::ops::Range;

/// Pause gap that triggers a new natural segment (seconds). Chosen to split
/// typical conversational pauses without fragmenting normal word spacing.
const SEGMENT_PAUSE_THRESHOLD_S: f64 = 0.9;

/// Maximum duration of a natural segment (seconds). Utterances longer than
/// this are split even when no pause, punctuation, or speaker change occurred.
const MAX_SEGMENT_DURATION_S: f64 = 30.0;

/// Sentence-ending punctuation that forces a segment boundary after the word
/// that carries it.
const SEGMENT_SENTENCE_END_PUNCTUATION: &[char] = &['.', '!', '?'];

/// Return the common speaker label for a group of words, if all words share
/// the same non-`None` speaker. Used to populate `Segment::speaker` only when
/// diarization or channel split produced labels.
fn segment_speaker(words: &[WordInfo]) -> Option<u32> {
    let first = words.first()?.speaker?;
    if words.iter().all(|w| w.speaker == Some(first)) {
        Some(first)
    } else {
        None
    }
}

/// Keep the original word range so text-only exports never clone word metadata.
pub(super) struct Cue {
    pub(super) start: f64,
    pub(super) end: f64,
    pub(super) text: String,
    words: Range<usize>,
}

impl Cue {
    fn flush(&mut self, cues: &mut Vec<Self>) {
        if self.text.is_empty() {
            return;
        }
        self.text.truncate(self.text.trim_end().len());
        cues.push(Self {
            start: self.start,
            end: self.end,
            text: std::mem::take(&mut self.text),
            words: self.words.clone(),
        });
        self.words.start = self.words.end;
    }

    fn start_line(&mut self, word: &WordInfo) {
        self.start = word.start;
        if let Some(speaker) = word.speaker {
            self.text.push_str(&format!("[SPEAKER_{speaker}] "));
        }
    }

    fn append(&mut self, word: &WordInfo) {
        if !self.text.is_empty() && !self.text.ends_with(' ') {
            self.text.push(' ');
        }
        self.text.push_str(&word.word);
        self.end = word.end;
        self.words.end += 1;
    }
}

pub(super) fn build_cues(words: &[WordInfo], max_chars: usize, max_words: usize) -> Vec<Cue> {
    let Some(first) = words.first() else {
        return Vec::new();
    };
    let mut cues = Vec::new();
    let mut current = Cue {
        start: first.start,
        end: first.end,
        text: String::new(),
        words: 0..0,
    };
    let mut speaker = None;
    let mut count = 0;
    for word in words {
        if speaker != word.speaker {
            current.flush(&mut cues);
            current.start_line(word);
            speaker = word.speaker;
            count = 0;
        }

        // Preserve the subtitle byte budget, including the label and separator.
        let too_long = max_chars > 0 && current.text.len() + 1 + word.word.len() > max_chars;
        let too_many = max_words > 0 && count >= max_words;
        if !current.text.is_empty() && (too_long || too_many) {
            current.flush(&mut cues);
            current.start_line(word);
            count = 0;
        }
        current.append(word);
        count += 1;
    }
    current.flush(&mut cues);
    cues
}

/// Group a word list into cue-sized segments, reusing the SRT/VTT cue
/// boundaries so every export format agrees on segment spans.
///
/// Each returned [`Segment`] carries the words that fall within its span, so a
/// consumer can render segment-level UI (e.g. `### [mm:ss]` sections) without
/// re-deriving offsets from the flat per-word list.
pub fn to_segments(words: &[WordInfo], max_chars: usize, max_words: usize) -> Vec<Segment> {
    build_cues(words, max_chars, max_words)
        .into_iter()
        .map(|cue| {
            let group = &words[cue.words];
            Segment {
                start: cue.start,
                end: cue.end,
                text: cue.text,
                words: group.to_vec(),
                speaker: segment_speaker(group),
            }
        })
        .collect()
}

fn starts_segment(start: f64, prev: &WordInfo, word: &WordInfo) -> bool {
    word.start - prev.end > SEGMENT_PAUSE_THRESHOLD_S
        || word.speaker != prev.speaker
        || prev
            .word
            .trim_end()
            .ends_with(SEGMENT_SENTENCE_END_PUNCTUATION)
        || word.end - start > MAX_SEGMENT_DURATION_S
}

fn new_segment(word: &WordInfo) -> Segment {
    Segment {
        start: word.start,
        end: word.end,
        text: word.word.clone(),
        words: vec![word.clone()],
        speaker: word.speaker,
    }
}

/// Group a word list into natural transcript segments using pause, sentence-end
/// punctuation, speaker change, and a maximum duration boundary.
///
/// This is the segmenter behind `POST /v1/transcribe?segments=true`. It is kept
/// separate from the SRT/VTT cue builder so subtitle line-breaking can remain
/// driven by `max_chars_per_line` / `max_words_per_line` while the JSON segment
/// array uses conversation-level boundaries.
pub fn to_transcript_segments(words: &[WordInfo]) -> Vec<Segment> {
    let Some((first, rest)) = words.split_first() else {
        return Vec::new();
    };
    let mut segments = Vec::new();
    let mut current = new_segment(first);
    let mut prev = first;
    for word in rest {
        if starts_segment(current.start, prev, word) {
            segments.push(current);
            current = new_segment(word);
        } else {
            current.text.push(' ');
            current.text.push_str(&word.word);
            current.end = word.end;
            current.words.push(word.clone());
        }
        prev = word;
    }
    segments.push(current);
    segments
}
