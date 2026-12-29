//! Shared input rules for synchronous files and queued jobs.

use gigastt_core::inference::{HotwordOverride, TranscribeOverrides, audio::TelephonyCodec};
use serde::Deserialize;

/// Transcription options stored with a job or supplied for a single upload.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct ExportParams {
    /// Export format: `json` (default), `txt`, `srt`, `vtt`, `md`.
    pub format: Option<String>,
    /// When set, the response carries `Content-Disposition: attachment` with this
    /// filename (or `transcript.<ext>` if the value is empty).
    pub download: Option<String>,
    /// Maximum characters per subtitle/caption line. `0` = unlimited.
    #[serde(default)]
    pub max_chars_per_line: Option<usize>,
    /// Maximum words per subtitle/caption line. `0` = unlimited.
    #[serde(default)]
    pub max_words_per_line: Option<usize>,
    /// Include per-word timestamps in Markdown output.
    #[serde(default)]
    pub word_timestamps: Option<bool>,
    /// Return cue-sized segments. In the default (JSON) response this adds a
    /// `segments` array; combined with `format=md` it switches Markdown to
    /// `### [mm:ss]` segment headers. Ignored for `txt`/`srt`/`vtt` (those are
    /// already flat / cue-based).
    #[serde(default)]
    pub segments: Option<bool>,
    /// Override punctuation and casing. Enabling requires a loaded model.
    #[serde(default)]
    pub punctuation: Option<bool>,
    /// Override inverse text normalization. Absent values use the engine default.
    #[serde(default)]
    pub itn: Option<bool>,
    /// Decode detected speech only. Enabling requires a loaded VAD model.
    #[serde(default)]
    pub vad: Option<bool>,
    /// Comma-separated bias phrases, up to 64 phrases of 64 characters.
    /// Omission keeps the engine biaser. An empty list disables it for this input.
    #[serde(default)]
    pub hotwords: Option<String>,
    /// Additive logit boost (default 5.0) when hotwords are supplied.
    #[serde(default)]
    pub hotwords_boost: Option<f32>,
    /// Require the loaded model to match the requested recognition head.
    #[serde(default)]
    pub variant: Option<String>,
    /// Channel handling for file transcription. `split` transcribes left/right
    /// channels as separate speakers. Defaults to mono mix.
    #[serde(default)]
    pub channels: Option<String>,
    /// Request speaker diarization. Mutually exclusive with `channels=split`.
    #[serde(default)]
    pub diarization: Option<bool>,
    /// Raw headerless telephony codec of the upload body: `pcmu` (alias
    /// `ulaw`), `pcma` (alias `alaw`), or `g722`. When set, the body is
    /// decoded as a raw byte stream of that codec instead of sniffing a
    /// container — for RTP dumps and Asterisk Monitor raw captures. Requires
    /// `sample_rate`.
    #[serde(default)]
    pub codec: Option<String>,
    /// Sample rate (Hz) of a raw `codec` upload — mandatory when `codec` is
    /// set (typical telephony: 8000). G.722 decodes to its native 16 kHz
    /// regardless; both 8000 (the SDP clock-rate convention) and 16000 are
    /// accepted for it.
    #[serde(default)]
    pub sample_rate: Option<u32>,
}

pub(super) struct InputError {
    pub code: &'static str,
    pub message: String,
}

impl ExportParams {
    /// Reject channel conflicts first, even when the codec is also invalid.
    pub(super) fn raw_codec(&self) -> Result<Option<(TelephonyCodec, u32)>, InputError> {
        if self.channels.as_deref() == Some("split") && self.diarization == Some(true) {
            return Err(InputError {
                code: "conflicting_modes",
                message: "channels=split and diarization=true are mutually exclusive".into(),
            });
        }
        let Some(name) = self.codec.as_deref() else {
            return Ok(None);
        };
        let codec = TelephonyCodec::from_name(name).ok_or_else(|| InputError {
            code: "unsupported_codec",
            message: "Unsupported codec. Supported: pcmu (ulaw), pcma (alaw), g722".into(),
        })?;
        let rate = self.sample_rate.ok_or_else(|| InputError {
            code: "invalid_sample_rate",
            message: "sample_rate is required when codec is set".into(),
        })?;
        codec
            .validate_sample_rate(rate)
            .map_err(|message| InputError {
                code: "invalid_sample_rate",
                message,
            })?;
        Ok(Some((codec, rate)))
    }

    pub(super) fn overrides(&self) -> TranscribeOverrides {
        TranscribeOverrides {
            punctuation: self.punctuation,
            itn: self.itn,
            vad: self.vad,
        }
    }

    /// Missing hotwords inherit the engine biaser. An empty list disables it.
    pub(super) fn hotwords(&self) -> Option<HotwordOverride> {
        self.hotwords
            .as_ref()
            .map(|raw| HotwordOverride::new(parse_hotwords_query(raw), self.hotwords_boost))
    }

    pub(super) fn matches_variant(&self, loaded: gigastt_core::model::ModelVariant) -> bool {
        self.variant
            .as_deref()
            .is_none_or(|name| name.parse().ok() == Some(loaded))
    }
}

/// Split a comma-separated `?hotwords=` value into trimmed non-empty phrases.
/// Empty input (or only empty segments) yields an empty list, which the engine
/// treats as force-off for this request.
pub(super) fn parse_hotwords_query(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}
