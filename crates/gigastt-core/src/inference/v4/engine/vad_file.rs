//! Explicit offline GigaAM VAD partitioning for v4 RNNT.

use std::{ops::Range, sync::atomic::AtomicBool};

use super::super::session::check_cancel;
use super::{V4Engine, V4Pcm, V4Transcription, inference_error};
use crate::{
    error::GigasttError,
    inference::v4::vad::{GigaamVad, GigaamVadSegment, MAX_SEGMENT_SAMPLES, RATE},
    model::TranscriptStyle,
    transcript::{TranscribeResult, WordInfo, aggregate_confidence},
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
        let ranges = segments.iter().copied().map(GigaamVadSegment::samples);
        let transcript = assemble(samples, ranges, cancel, |pcm| {
            self.transcribe_in_slot(V4Pcm::full(pcm), style, cancel)
                .map(segment_result)
        })?;
        Ok(V4VadTranscription {
            transcript,
            segments,
        })
    }
}

fn segment_result(r: V4Transcription) -> TranscribeResult {
    TranscribeResult {
        text: r.text,
        words: r.words,
        duration_s: r.duration_s,
        confidence: r.confidence,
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
    check_cancel(cancel)?;
    let ranges: Vec<_> = ranges.into_iter().collect();
    validate_ranges(&ranges, samples.len())?;
    let mut text = String::new();
    let mut words = Vec::new();
    for r in ranges {
        check_cancel(cancel)?;
        let start = r.start as f64 / RATE as f64;
        let end = r.end as f64 / RATE as f64;
        let length = r.len() as f64 / RATE as f64;
        let part = run(&samples[r])?;
        check_cancel(cancel)?;
        if part.duration_s != length {
            return Err(invalid(
                "GigaAM VAD segment duration does not match its source slice",
            ));
        }
        append_text(&mut text, &part.text);
        for mut word in part.words {
            offset_word(&mut word, start, end, length)?;
            words.push(word);
        }
    }
    check_cancel(cancel)?;
    Ok(TranscribeResult {
        confidence: aggregate_confidence(&words),
        text,
        words,
        duration_s: samples.len() as f64 / RATE as f64,
    })
}

fn validate_ranges(ranges: &[Range<usize>], samples: usize) -> Result<(), GigasttError> {
    let mut previous = 0;
    for r in ranges {
        if r.start < previous
            || r.end > samples
            || r.end <= r.start
            || !(crate::inference::N_FFT..=MAX_SEGMENT_SAMPLES).contains(&r.len())
        {
            return Err(invalid("GigaAM VAD produced an invalid ASR partition"));
        }
        previous = r.end;
    }
    Ok(())
}

fn append_text(text: &mut String, part: &str) {
    if part.trim().is_empty() {
        return;
    }
    if !text.is_empty()
        && !text.ends_with(char::is_whitespace)
        && !part.starts_with(char::is_whitespace)
    {
        text.push(' ');
    }
    text.push_str(part);
}

fn offset_word(word: &mut WordInfo, start: f64, end: f64, length: f64) -> Result<(), GigasttError> {
    if !word.start.is_finite()
        || !word.end.is_finite()
        || !(0.0..=length).contains(&word.start)
        || !(word.start..=length).contains(&word.end)
    {
        return Err(invalid(
            "v4 word timestamps do not fit the GigaAM VAD segment",
        ));
    }
    // Preserve exact physical EOF without rounding the source boundary twice.
    let offset = |time| if time == length { end } else { start + time };
    word.start = offset(word.start);
    word.end = offset(word.end);
    if !(start..=end).contains(&word.start) || !(word.start..=end).contains(&word.end) {
        return Err(invalid(
            "offset v4 word timestamps are outside the source segment",
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "file-decode", not(miri)))]
#[path = "vad_file/tests/oracle.rs"]
mod oracle;
#[cfg(test)]
mod tests;
