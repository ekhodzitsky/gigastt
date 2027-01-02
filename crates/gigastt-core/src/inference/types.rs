//! File-transcription requests, overrides and channel result assembly.

use crate::transcript::{TranscribeResult, aggregate_confidence};

mod overrides;
mod request;

pub use overrides::{
    DEFAULT_HOTWORDS_BOOST, HotwordError, HotwordOverride, MAX_HOTWORD_PHRASE_CHARS,
    MAX_HOTWORDS_PER_REQUEST, OverrideError, TranscribeOverrides,
};
pub use request::{TranscribeRequest, TranscribeSource};

/// Merge per-channel [`TranscribeResult`]s into a single chronologically ordered
/// result. Each channel is assigned a zero-based speaker label (`speaker_0`,
/// `speaker_1`, …). Words are sorted by `start`; equal timestamps are ordered by
/// channel index for stability.
pub fn merge_channel_results(per_channel: Vec<TranscribeResult>) -> TranscribeResult {
    let mut all_words = Vec::new();
    let mut duration_s = 0.0_f64;
    for (channel_idx, mut result) in per_channel.into_iter().enumerate() {
        let speaker = channel_idx as u32;
        for w in &mut result.words {
            w.speaker = Some(speaker);
        }
        duration_s = duration_s.max(result.duration_s);
        all_words.extend(result.words);
    }

    all_words.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then_with(|| a.speaker.cmp(&b.speaker))
    });

    let text = all_words
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    TranscribeResult {
        confidence: aggregate_confidence(&all_words),
        text,
        words: all_words,
        duration_s,
    }
}

/// Outcome of an offline speaker-diarization attempt for a file-transcription
/// request.
///
/// Recorded into the caller-supplied [`TranscribeRequest::diarization_outcome`]
/// sink so a `?diarization=true` request that ends up with no speaker labels can
/// be surfaced *with a reason* instead of returning an all-empty-speaker
/// transcript silently (HTTP 200 today). The sink is written only when
/// diarization was requested; a plain transcript leaves it untouched.
///
/// A new variant is additive: the enum is `#[non_exhaustive]`, and downstream
/// mappers already need a catch-all arm.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DiarizationOutcome {
    /// Speaker turns were produced and each word labeled.
    Applied,
    /// Requested, but no speaker encoder is available — the model file is
    /// absent or failed to load, or this build lacks the `diarization-runtime` feature.
    /// Server capability is advertised on `/health` and the WebSocket `Ready`
    /// message; this reports it per request.
    NoSpeakerModel,
    /// The clusterer refused the input because it exceeds the maximum duration
    /// it can process in a single global pass. Both fields are seconds of audio,
    /// as reported by the clusterer (not re-derived here).
    DurationCeiling {
        /// Length of the submitted audio.
        input_secs: f64,
        /// The clusterer's single-pass ceiling.
        ceiling_secs: f64,
    },
    /// Attempted but the diarization pipeline failed for another reason (already
    /// logged); no numbers to report.
    Failed,
}

#[cfg(test)]
#[path = "types/tests/overrides_and_merge.rs"]
mod override_and_merge_tests;
