//! Ordered overlap stitching, cumulative progress and suffix publication.
use super::*;
use std::ops::Range;

#[derive(Default)]
pub(super) struct WindowTranscript {
    pub(super) words: Vec<WordInfo>,
    end_sample: usize,
    mapped_stable: usize,
}

impl WindowTranscript {
    /// The last window can be anchored at EOF. Place the seam at the
    /// midpoint of the actual overlap, not the nominal configured overlap.
    pub(super) fn stitch(
        &mut self,
        span: Range<usize>,
        words: Vec<WordInfo>,
        ctl: DecodeControls<'_>,
    ) -> usize {
        // An abort before any new word must not trim the previous tail.
        let merged = std::mem::take(&mut self.words);
        let extends = words
            .last()
            .is_some_and(|word| merged.last().is_none_or(|previous| word.end > previous.end));
        let (updated, retained) = if ctl.aborted() && !extends {
            let retained = merged.len();
            (merged, retained)
        } else {
            stitch_chunk_words_retained(merged, words, overlap_seconds(self.end_sample, span.start))
        };
        if !ctl.aborted() {
            ctl.report(span.end as u64);
        }
        self.end_sample = span.end;
        self.words = updated;
        retained
    }

    pub(super) fn publish(
        &mut self,
        windows: &dyn PcmWindows,
        ctl: DecodeControls<'_>,
        retained: usize,
    ) -> Result<(), GigasttError> {
        if ctl.on_partial.is_some() {
            // VAD regions may grow after a partial clipped the preceding tail.
            let retained = retained.min(self.mapped_stable);
            let suffix = &self.words[retained..];
            let boundary = windows.remap_stable_before();
            self.mapped_stable = retained
                + suffix
                    .iter()
                    .position(|word| word.start > boundary || word.end > boundary)
                    .unwrap_or(suffix.len());
            let mut original = suffix.to_vec();
            windows.remap_words(&mut original);
            ctl.publish_update(WordUpdate {
                retained,
                words: original,
                channel: None,
            });
        }
        ctl.check_abort()
    }
}
