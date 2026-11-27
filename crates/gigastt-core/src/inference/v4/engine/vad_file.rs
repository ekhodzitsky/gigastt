//! Explicit offline GigaAM VAD partitioning for v4 RNNT.

use std::{ops::Range, sync::atomic::AtomicBool};

use super::{V4Engine, V4Pcm, decode, inference_error};
use crate::{
    error::GigasttError,
    inference::v4::vad::{GigaamVad, GigaamVadSegment, MAX_SEGMENT_SAMPLES, RATE},
    model::TranscriptStyle,
    transcript::{TranscribeResult, aggregate_confidence},
};

/// Full-source transcript and the explicit GigaAM VAD plan used by the engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct V4VadTranscription {
    /// Transcript words on the original source timeline; duration covers all PCM.
    pub transcript: TranscribeResult,
    /// Nonoverlapping original-PCM intervals submitted to the v4 recognizer.
    pub segments: Vec<GigaamVadSegment>,
}

impl V4Engine {
    /// Recognize explicit GigaAM VAD segments, without adjusting source PCM or
    /// falling back to ordinary file processing. A silence-only input performs
    /// no ASR. The separate sidecar bounds the source to two minutes and each
    /// admitted segment to 30 seconds. Cancellation returns no partial result.
    pub fn transcribe_with_gigaam_vad(
        &self,
        samples: &[f32],
        style: TranscriptStyle,
        vad: &GigaamVad,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4VadTranscription, GigasttError> {
        let _slot = self.acquire(cancel)?;
        let segments = vad.segments(samples, cancel)?;
        let transcript = self.transcribe_vad_in_slot(
            samples,
            segments.iter().copied().map(GigaamVadSegment::samples),
            style,
            cancel,
        )?;
        Ok(V4VadTranscription {
            transcript,
            segments,
        })
    }

    fn transcribe_vad_in_slot(
        &self,
        samples: &[f32],
        ranges: impl IntoIterator<Item = Range<usize>>,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<TranscribeResult, GigasttError> {
        assemble(samples, ranges, cancel, |pcm| {
            let r = self.transcribe_in_slot(V4Pcm::full(pcm), style, cancel)?;
            Ok(TranscribeResult {
                text: r.text,
                words: r.words,
                duration_s: r.duration_s,
                confidence: r.confidence,
            })
        })
    }
}

fn invalid(message: &'static str) -> GigasttError {
    inference_error(anyhow::anyhow!(message))
}

fn assemble(
    samples: &[f32],
    ranges: impl IntoIterator<Item = Range<usize>>,
    cancel: Option<&AtomicBool>,
    mut run: impl FnMut(&[f32]) -> Result<TranscribeResult, GigasttError>,
) -> Result<TranscribeResult, GigasttError> {
    decode::check_cancel(cancel)?;
    let ranges: Vec<_> = ranges.into_iter().collect();
    let mut previous = 0;
    for r in &ranges {
        if r.start < previous
            || r.end > samples.len()
            || r.end <= r.start
            || !(320..=MAX_SEGMENT_SAMPLES).contains(&r.len())
        {
            return Err(invalid("GigaAM VAD produced an invalid ASR partition"));
        }
        previous = r.end;
    }

    let mut text = String::new();
    let mut words = Vec::new();
    for r in ranges {
        decode::check_cancel(cancel)?;
        let start = r.start as f64 / RATE as f64;
        let end = r.end as f64 / RATE as f64;
        let length = r.len() as f64 / RATE as f64;
        let part = run(&samples[r])?;
        decode::check_cancel(cancel)?;
        if part.duration_s != length {
            return Err(invalid(
                "GigaAM VAD segment duration does not match its source slice",
            ));
        }
        if !part.text.trim().is_empty() {
            if !text.is_empty()
                && !text.ends_with(char::is_whitespace)
                && !part.text.starts_with(char::is_whitespace)
            {
                text.push(' ');
            }
            text.push_str(&part.text);
        }
        for mut word in part.words {
            if !word.start.is_finite()
                || !word.end.is_finite()
                || !(0.0..=length).contains(&word.start)
                || !(word.start..=length).contains(&word.end)
            {
                return Err(invalid(
                    "v4 word timestamps do not fit the GigaAM VAD segment",
                ));
            }
            // Map an exact local EOF to the exact physical source boundary.
            // This avoids a second rounding of the same endpoint, without
            // accepting or clipping an out-of-range local timestamp.
            word.start = if word.start == length {
                end
            } else {
                start + word.start
            };
            word.end = if word.end == length {
                end
            } else {
                start + word.end
            };
            if !(start..=end).contains(&word.start) || !(word.start..=end).contains(&word.end) {
                return Err(invalid(
                    "offset v4 word timestamps are outside the source segment",
                ));
            }
            words.push(word);
        }
    }
    decode::check_cancel(cancel)?;
    Ok(TranscribeResult {
        confidence: aggregate_confidence(&words),
        text,
        words,
        duration_s: samples.len() as f64 / RATE as f64,
    })
}

#[cfg(all(test, feature = "file-decode", not(miri)))]
mod oracle;
#[cfg(test)]
mod tests;
