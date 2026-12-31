//! Readable snapshots with immutable file-window chunks and owned read results.
use std::sync::Arc;

use super::WordUpdate;
use super::assembler::{append_words, partial_segment};
use crate::transcript::{TranscriptSegment, WordInfo};

struct WordChunk {
    previous: Option<Arc<WordChunk>>,
    words: Arc<[WordInfo]>,
    used: usize,
    total: usize,
}

impl std::fmt::Debug for WordChunk {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WordChunk")
            .field("used", &self.used)
            .field("total", &self.total)
            .field("has_previous", &self.previous.is_some())
            .finish()
    }
}

impl Drop for WordChunk {
    fn drop(&mut self) {
        // Long recordings can contain many windows. Release unshared history
        // iteratively rather than overflowing the stack through Arc's drops.
        let mut previous = self.previous.take();
        while let Some(chunk) = previous {
            match Arc::try_unwrap(chunk) {
                Ok(mut chunk) => previous = chunk.previous.take(),
                Err(_) => break,
            }
        }
    }
}

fn retain_prefix(mut head: Option<Arc<WordChunk>>, retained: usize) -> Option<Arc<WordChunk>> {
    if retained == 0 {
        return None;
    }
    while let Some(chunk) = head {
        if retained >= chunk.total {
            return Some(chunk);
        }
        let before = chunk.total - chunk.used;
        if retained <= before {
            head = chunk.previous.clone();
            continue;
        }
        let used = retained - before;
        // A truncated view normally shares a bounded window allocation. Compact
        // when more than half would be abandoned, bounding retained word storage
        // to twice the visible words even after repeated deep truncation.
        let words = if used < chunk.words.len().div_ceil(2) {
            Arc::from(&chunk.words[..used])
        } else {
            chunk.words.clone()
        };
        return Some(Arc::new(WordChunk {
            previous: chunk.previous.clone(),
            words,
            used,
            total: retained,
        }));
    }
    None
}

fn collect_words(head: &Option<Arc<WordChunk>>, output: &mut Vec<WordInfo>) {
    let mut chunks = Vec::new();
    let mut cursor = head.as_ref();
    while let Some(chunk) = cursor {
        chunks.push(chunk);
        cursor = chunk.previous.as_ref();
    }
    for chunk in chunks.into_iter().rev() {
        output.extend_from_slice(&chunk.words[..chunk.used]);
    }
}

#[derive(Debug, Clone)]
enum SnapshotData {
    Segment(Arc<TranscriptSegment>),
    File {
        channels: Vec<Option<Arc<WordChunk>>>,
        split: bool,
        timestamp: f64,
    },
}

fn file_segment(
    channels: &[Option<Arc<WordChunk>>],
    split: bool,
    timestamp: f64,
) -> TranscriptSegment {
    let capacity = channels.iter().flatten().map(|head| head.total).sum();
    let mut words = Vec::with_capacity(capacity);
    for channel in channels {
        collect_words(channel, &mut words);
    }
    if split {
        words.sort_by(|a, b| {
            a.start
                .total_cmp(&b.start)
                .then_with(|| a.speaker.cmp(&b.speaker))
        });
    }
    let text_capacity =
        words.iter().map(|word| word.word.len()).sum::<usize>() + words.len().saturating_sub(1);
    let mut text = String::with_capacity(text_capacity);
    append_words(&mut text, &words);
    partial_segment(text, String::new(), words, timestamp)
}

/// Last readable transcript, shared with the caller of a blocking decode.
/// Updated after each file window, streaming hypothesis, or interrupted decode.
/// A snapshot is provisional and never represents successful completion.
#[derive(Debug, Default)]
pub struct TranscriptSnapshot(parking_lot::Mutex<Option<SnapshotData>>);

impl TranscriptSnapshot {
    pub(crate) fn clear(&self) {
        let old = self.0.lock().take();
        drop(old);
    }

    /// Read the latest snapshot, including after cancellation or timeout.
    /// Copies words/text outside the state lock; split-channel reads additionally
    /// sort the result into chronological order.
    pub fn get(&self) -> Option<TranscriptSegment> {
        let snapshot = self.0.lock().clone()?;
        match snapshot {
            SnapshotData::Segment(segment) => Some((*segment).clone()),
            SnapshotData::File {
                channels,
                split,
                timestamp,
            } => Some(file_segment(&channels, split, timestamp)),
        }
    }

    pub(crate) fn store(&self, mut segment: TranscriptSegment) {
        segment.is_final = false;
        segment.speech_final = false;
        segment.endpoint_reason = None;
        let old = self
            .0
            .lock()
            .replace(SnapshotData::Segment(Arc::new(segment)));
        drop(old);
    }
}

/// One decode request's independent publication history. The shared sink never
/// applies deltas: concurrent requests can safely publish complete snapshots.
#[derive(Default)]
pub(crate) struct SnapshotPublisher {
    channels: Vec<Option<Arc<WordChunk>>>,
    split: bool,
}

impl SnapshotPublisher {
    pub(crate) fn publish(
        &mut self,
        snapshot: &TranscriptSnapshot,
        update: WordUpdate,
        timestamp: f64,
    ) {
        self.apply(update);
        let next = SnapshotData::File {
            channels: self.channels.clone(),
            split: self.split,
            timestamp,
        };
        let old = snapshot.0.lock().replace(next);
        drop(old);
    }

    fn apply(&mut self, update: WordUpdate) {
        let WordUpdate {
            retained,
            mut words,
            channel,
        } = update;
        if let Some(channel) = channel {
            for word in &mut words {
                word.speaker = Some(channel as u32);
            }
        }
        let words: Arc<[WordInfo]> = words.into();
        let index = channel.unwrap_or(0);
        if self.split != channel.is_some() || (index == 0 && retained == 0) {
            self.channels.clear();
        }
        self.split = channel.is_some();
        self.channels
            .resize_with(self.channels.len().max(index + 1), || None);
        let previous = retain_prefix(self.channels[index].take(), retained);
        let before = previous.as_ref().map_or(0, |chunk| chunk.total);
        debug_assert_eq!(before, retained, "publication retained unavailable words");
        self.channels[index] = if words.is_empty() {
            previous
        } else {
            Some(Arc::new(WordChunk {
                previous,
                total: before + words.len(),
                used: words.len(),
                words,
            }))
        };
    }
}

#[cfg(test)]
mod tests;
