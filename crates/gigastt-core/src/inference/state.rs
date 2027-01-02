//! Streaming/session state and transcript assembly.

use serde::{Deserialize, Serialize};

use super::PRED_HIDDEN;
use super::audio;
#[cfg(feature = "diarization-runtime")]
use super::diarization::StreamingDiarizationState;
use super::features::{MelBuffers, MelSpectrogram};
use crate::transcript::WordInfo;

/// Validated decoder blank-run duration for streaming auto mode without VAD.
/// This measures absence of decoded tokens, not acoustic silence. Values are
/// rounded up to encoder frames. The upper bound stays below the minimum
/// streaming window cap; use VAD or manual endpointing for longer pauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndpointSilence(u32);

impl EndpointSilence {
    pub const DEFAULT_MS: u32 = 600;
    pub const MIN_MS: u32 = 40;
    pub const MAX_MS: u32 = 2000;

    pub fn new(milliseconds: u32) -> Result<Self, crate::error::GigasttError> {
        if !(Self::MIN_MS..=Self::MAX_MS).contains(&milliseconds) {
            return Err(crate::error::GigasttError::InvalidInput {
                message: "endpoint_silence_ms must be between 40 and 2000".into(),
            });
        }
        Ok(Self(milliseconds))
    }

    pub fn milliseconds(self) -> u32 {
        self.0
    }

    pub(crate) fn frames(self) -> usize {
        let frame_ms = (super::HOP_LENGTH * super::ENCODER_SUBSAMPLING / 16) as u32;
        self.0.div_ceil(frame_ms) as usize
    }
}

impl Default for EndpointSilence {
    fn default() -> Self {
        Self(Self::DEFAULT_MS)
    }
}

#[non_exhaustive]
pub struct DecoderState {
    /// LSTM hidden state vector (length [`PRED_HIDDEN`]).
    pub h: Vec<f32>,
    /// LSTM cell state vector (length [`PRED_HIDDEN`]).
    pub c: Vec<f32>,
    /// Previously emitted token ID (initialized to `blank_id`).
    pub prev_token: i64,
    /// Count of consecutive blank frames (used for endpointing).
    pub consecutive_blanks: usize,
    pub(crate) endpoint_blank_threshold: usize,
}

impl DecoderState {
    /// Create a new decoder state initialized to zeros with the given blank token ID.
    pub fn new(blank_id: usize) -> Self {
        Self {
            h: vec![0.0; PRED_HIDDEN],
            c: vec![0.0; PRED_HIDDEN],
            prev_token: blank_id as i64,
            consecutive_blanks: 0,
            endpoint_blank_threshold: EndpointSilence::default().frames(),
        }
    }
}

/// Per-connection streaming state that persists across audio chunks.
///
/// Created via [`crate::inference::Engine::create_state`]. Holds the decoder LSTM state, an audio
/// sample buffer for incomplete frames, and accumulated transcript text/words.
/// Pass this to [`crate::inference::Engine::process_chunk`] for each incoming audio chunk and
/// [`crate::inference::Engine::try_finish_stream`] when the stream ends.
#[non_exhaustive]
pub struct StreamingState {
    /// Public text commitment policy, scoped to the current utterance.
    pub commit_policy: CommitPolicy,
    /// Cooperative cancellation for this stream. Once set, create a new state
    /// to start another stream; a failed state cannot resume decoding.
    pub abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Optional snapshot readable while a blocking decode owns this state.
    pub partial: Option<std::sync::Arc<TranscriptSnapshot>>,
    pub(crate) failed: bool,
    /// Decoder LSTM hidden state (persisted across chunks).
    pub decoder: DecoderState,
    /// Leftover audio samples that didn't fill a complete frame.
    pub audio_buffer: Vec<f32>,
    /// Accumulated transcript builder (reset on endpointing).
    pub assembler: TranscriptAssembler,
    /// Absolute sample offset (@16kHz) of `audio_buffer[0]`: how much committed
    /// audio has slid off the front. Drives absolute word timestamps
    /// (encoder-frame offset = this / (HOP_LENGTH * ENCODER_SUBSAMPLING)).
    pub window_start_samples: usize,
    /// Leading samples of `audio_buffer` that are already-emitted left context;
    /// words decoded within this region are suppressed (not re-emitted).
    pub context_samples: usize,
    /// New samples accumulated since the last decode. The encoder re-runs only
    /// once this reaches `STREAM_DECODE_STRIDE_SAMPLES`, then resets to 0 — this
    /// is what keeps the stream real-time (re-decoding the window is the cost).
    pub pending_samples: usize,
    /// Optional cached resampler for non-16kHz streams.
    pub resampler: Option<rubato::Async<f32>>,
    /// Reusable FFT buffer for mel spectrogram (avoids per-chunk allocation).
    pub mel_fft_input: Vec<rustfft::num_complex::Complex<f32>>,
    /// Reusable power spectrum buffer for mel spectrogram.
    pub mel_power: Vec<f32>,
    /// Reusable mel-output buffer (avoids per-chunk allocation).
    pub mel_output: Vec<f32>,
    /// Reusable resampler output buffer (avoids per-chunk allocation).
    pub resample_output_buf: Vec<f32>,
    /// Optional VAD endpoint detector (present only when the engine has a VAD).
    /// Fed every chunk's raw samples to track trailing silence; when it fires,
    /// `process_chunk` finalizes the current segment. `None` = no VAD, and
    /// endpointing falls back to the decoder's blank-run heuristic alone;
    /// `Some` = the VAD owns endpointing and the blank-run heuristic is ignored.
    pub vad_endpointer: Option<crate::vad::VadEndpointer>,
    /// Per-session punctuation/casing-restoration override applied to **final**
    /// segments only (`None` = engine boot default). Set by the WS `configure`
    /// message; SSE and FFI streaming leave it `None` so the boot policy
    /// applies. Partials always stay raw.
    pub punctuation: Option<bool>,
    /// Per-session inverse-text-normalization override applied to **final**
    /// segments only (`None` = engine boot default).
    pub itn: Option<bool>,
    /// Per-session utterance-end policy (from engine boot or WS `configure`).
    pub endpoint_mode: EndpointMode,
    /// Decoder blank-run threshold; only used by auto mode without VAD.
    pub endpoint_silence: EndpointSilence,
    /// Length of the longest text-equal prefix shared by the previous live tail
    /// and the latest window hypothesis — how much of the tail is stable enough
    /// to commit at the window cap. Updated by `decode_window` on every pass.
    pub agreed_prefix: usize,
    /// Consecutive window-cap hits with zero hypothesis agreement. A bounded
    /// streak forces a full-tail commit so a pathological stream cannot grow
    /// the retained buffer without bound.
    pub cap_streak: usize,
    /// Diarization state (present only when diarization is enabled).
    #[cfg(feature = "diarization-runtime")]
    pub diarization_state: Option<StreamingDiarizationState>,
}

impl StreamingState {
    /// Whether cancellation or a finalization failure made this stream terminal.
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    pub(crate) fn abort_requested(&self) -> bool {
        self.failed
            || self
                .abort
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// File-window suffix replacement, scoped to one optional channel.
pub(crate) struct WordUpdate {
    pub(crate) retained: usize,
    pub(crate) words: Vec<WordInfo>,
    pub(crate) channel: Option<usize>,
}

mod snapshot;
pub(crate) use snapshot::SnapshotPublisher;
pub use snapshot::TranscriptSnapshot;

/// Audio feature extraction pipeline.
///
/// Owns the `MelSpectrogram` and handles audio buffering, resampling,
/// and log-mel feature extraction. Extracted so `Engine` does not need to
/// own the low-level signal-processing details directly.
pub struct FeatureExtractor {
    mel: MelSpectrogram,
    file_mel: Option<MelSpectrogram>,
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureExtractor {
    /// Select the author's E2E file frontend when explicitly requested.
    /// Engine loading uses this for FP32 packs; INT8 and streaming keep legacy coefficients.
    pub(crate) fn for_variant(variant: crate::model::ModelVariant) -> Self {
        if variant == crate::model::ModelVariant::E2eRnnt {
            Self {
                mel: MelSpectrogram::new(),
                file_mel: Some(MelSpectrogram::new_e2e_rnnt()),
            }
        } else {
            Self::new()
        }
    }

    /// Create a new feature extractor with a freshly initialized mel spectrogram.
    pub fn new() -> Self {
        Self {
            mel: MelSpectrogram::new(),
            file_mel: None,
        }
    }

    /// Prepare incoming samples (append to buffer, return the usable sample count if available).
    pub fn prepare_buffer(&self, samples: &[f32], audio_buffer: &mut Vec<f32>) -> Option<usize> {
        audio::prepare_audio_buffer(samples, audio_buffer)
    }

    /// Compute log-mel features from 16 kHz f32 samples, reusing state buffers.
    /// The complex buffer retains the FFT input followed by plan-specific scratch.
    pub fn compute_mel(
        &self,
        samples: &[f32],
        fft_buf: &mut Vec<rustfft::num_complex::Complex<f32>>,
        power_buf: &mut Vec<f32>,
        output_buf: &mut Vec<f32>,
    ) -> usize {
        self.mel.compute_with_buffers(
            samples,
            MelBuffers {
                fft_input: fft_buf,
                power: power_buf,
            },
            output_buf,
        )
    }

    /// One-shot mel computation (for file transcription where buffer reuse is unnecessary).
    pub fn compute(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        self.file_mel.as_ref().unwrap_or(&self.mel).compute(samples)
    }
}

/// Streaming utterance-end policy for WebSocket (and other streaming) sessions.
///
/// The encoder window cap is **never** an utterance endpoint under any mode —
/// it only commits a stable prefix so the next partial keeps growing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EndpointMode {
    /// Default: VAD silence (if attached) or decoder blank-run ends utterances.
    #[default]
    Auto,
    /// Voice-assistant friendly: only VAD silence ends utterances automatically.
    /// Blank-run is ignored even without a VAD — pair with `--vad` or rely on
    /// client `stop`. Window cap never finalizes.
    Assistant,
    /// Only explicit `stop` / flush ends utterances (no blank, no VAD endpoint).
    Manual,
}

impl EndpointMode {
    /// Parse a wire / CLI token (`auto` | `assistant` | `manual`).
    pub fn parse_token(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "assistant" => Some(Self::Assistant),
            "manual" => Some(Self::Manual),
            _ => None,
        }
    }

    /// Canonical wire token for this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Assistant => "assistant",
            Self::Manual => "manual",
        }
    }
}

/// When streaming text becomes immutable, until the next utterance starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CommitPolicy {
    /// Defer commitment if final-only text processing is enabled; otherwise
    /// expose the assembler's stable prefix. Preserves legacy `text` output.
    #[default]
    Auto,
    /// Keep all public text tentative until a true endpoint or explicit flush.
    OnFinalize,
    /// Expose the stable prefix and never rewrite it, including at Final.
    StablePrefix,
}

impl CommitPolicy {
    /// Parse a WS configure or SSE query token, accepting either letter case.
    pub fn parse_token(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "on_finalize" => Some(Self::OnFinalize),
            "stable_prefix" => Some(Self::StablePrefix),
            _ => None,
        }
    }
}

/// Streaming transcript assembler.
///
/// Accumulates recognized words and builds partial / final [`crate::transcript::TranscriptSegment`]
/// payloads. Separated from `Engine` so the segment-building policy can be tested
/// in isolation without loading ONNX models.
///
/// Holds a **committed** (stable) prefix plus a **live** tail. Window-cap slides
/// move the live tail into the committed prefix without ending the utterance;
/// true endpoints (`finalize`) take both and reset.
#[derive(Default)]
pub struct TranscriptAssembler {
    committed_text: String,
    committed_words: Vec<WordInfo>,
    text: String,
    words: Vec<WordInfo>,
}

mod assembler;

#[cfg(test)]
mod tests;
