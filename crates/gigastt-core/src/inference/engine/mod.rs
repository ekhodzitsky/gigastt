//! ONNX Runtime inference engine for GigaAM v3.

use anyhow::Context;
use std::path::{Path, PathBuf};

use crate::error::GigasttError;
use crate::model::ModelVariant;
use crate::runtime::factory::RuntimeFactory;
use crate::runtime::production_factory_variant_with_cache;
use crate::runtime::tensor::{Shape, TensorDataView};
use crate::transcript::{
    EndpointReason, TranscribeResult, TranscriptSegment, WordInfo, aggregate_confidence,
};

use super::audio;
#[cfg(feature = "file-decode")]
use super::audio::WindowSpec;
use super::audio::{PcmWindow, PcmWindows, SliceWindows};
use super::bias;
use super::ctc;
use super::decode;
use super::load_files::{
    ResolvedModelFiles, encoder_model_path, load_triplets_runtime, resolve_variant_required,
};
use super::pool::{Pool, PoolError, PoolGuard, SessionPool, SessionTriplet};
use super::sizing;
use super::state::{
    CommitPolicy, DecoderState, EndpointMode, FeatureExtractor, StreamingState,
    TranscriptAssembler, WordUpdate,
};
use super::token_format::{TokenFormatter, overlap_seconds, stitch_chunk_words_retained};
use super::tokenizer::Tokenizer;
use super::types::{
    DEFAULT_HOTWORDS_BOOST, DiarizationOutcome, HotwordError, HotwordOverride,
    MAX_HOTWORD_PHRASE_CHARS, MAX_HOTWORDS_PER_REQUEST, OverrideError, TranscribeOverrides,
    TranscribeRequest, TranscribeSource, merge_channel_results,
};
use super::windows::{
    STREAM_CAP_STREAK_MAX, STREAM_COMMIT_HORIZON_SECS, STREAM_DECODE_STRIDE_SAMPLES,
    STREAM_LEFT_CONTEXT_SAMPLES, STREAM_MAX_WINDOW_SAMPLES, window_spec,
};
use super::{ENCODER_SUBSAMPLING, HOP_LENGTH, N_FFT, N_MELS, SECONDS_PER_FRAME, now_timestamp};

#[cfg(feature = "diarization-runtime")]
use super::diarization::{self, LazySpeakerEncoder};

type PartialSink<'a> = &'a dyn Fn(WordUpdate);

/// Cooperative-run hooks threaded through the decode call chain.
///
/// Absent hooks preserve the historical decode path. `abort` is polled before
/// encoding and between tokens/frames; a native encoder Run is not interrupted.
/// `on_progress` receives cumulative processed 16 kHz samples after each whole
/// window, summed across channels; `on_partial` receives provisional words,
/// including on cancellation.
#[derive(Clone, Copy, Default)]
pub(crate) struct DecodeControls<'a> {
    pub(crate) abort: Option<&'a (dyn Fn() -> bool + Sync)>,
    pub(crate) on_progress: Option<&'a dyn Fn(u64)>,
    pub(crate) on_partial: Option<PartialSink<'a>>,
    pub(crate) file_zero_context: bool,
}

#[derive(Clone, Copy)]
struct DecodeOptions<'a> {
    overrides: &'a TranscribeOverrides,
    hotwords: Option<&'a HotwordOverride>,
    ctl: DecodeControls<'a>,
}

struct Postprocess {
    itn: bool,
    punctuation: bool,
}

impl DecodeControls<'_> {
    pub(crate) fn publish(&self, words: &[WordInfo]) {
        if self.on_partial.is_some() {
            self.publish_update(WordUpdate {
                retained: 0,
                words: words.to_vec(),
                channel: None,
            });
        }
    }

    pub(crate) fn publish_update(&self, update: WordUpdate) {
        if let Some(on_partial) = self.on_partial {
            on_partial(update);
        }
    }

    pub(crate) fn check_abort(&self) -> Result<(), GigasttError> {
        if self.aborted() {
            Err(GigasttError::Cancelled)
        } else {
            Ok(())
        }
    }
    /// True once the caller has requested cancellation.
    #[inline]
    pub(crate) fn aborted(&self) -> bool {
        self.abort.is_some_and(|a| a())
    }

    /// Report cumulative processed 16 kHz samples, if a sink is attached.
    #[inline]
    pub(crate) fn report(&self, processed_16k_samples: u64) {
        if let Some(on_progress) = self.on_progress {
            on_progress(processed_16k_samples);
        }
    }
}

/// Default to one session on Android and two elsewhere. CPU ORT can share
/// prepacked weights, but each extra slot still costs memory. Remeasure
/// pool RSS after ORT upgrades before increasing `--pool-size`.
#[cfg(target_os = "android")]
const DEFAULT_POOL_SIZE: usize = 1;
#[cfg(not(target_os = "android"))]
const DEFAULT_POOL_SIZE: usize = 2;

/// ONNX Runtime inference engine for GigaAM v3 (`rnnt` head by default).
///
/// Thread-safe: inference sessions live in a [`SessionPool`] so `Engine` can be
/// shared across connections via `Arc<Engine>`. The pool size acts as the
/// concurrency limit — no separate semaphore needed. Typical usage:
///
/// ```ignore
/// let engine = Engine::load("~/.gigastt/models")?;
/// let mut guard = engine.pool.checkout().await?;
/// let result = engine.transcribe_file("audio.wav", &mut guard)?;
/// // result.text; guard is returned to the pool on drop
/// ```
///
/// For streaming recognition, use [`create_state`](Engine::create_state) +
/// [`process_chunk`](Engine::process_chunk) + [`flush_state`](Engine::flush_state).
pub struct Engine {
    speech_admission: Option<Box<Engine>>,
    /// Interactive WebSocket and SSE sessions. REST shares this pool unless split off.
    pub pool: SessionPool,
    /// Dedicated REST sessions, when reserved at load time.
    pub batch_pool: Option<SessionPool>,
    tokenizer: Tokenizer,
    features: FeatureExtractor,
    /// Detected head. Automatic punctuation applies only to bare RNN-T output.
    variant: ModelVariant,
    /// Optional punctuation and casing for file results and final streaming segments.
    punctuator: Option<crate::punctuation::Punctuator>,
    /// Optional inverse text normalization before punctuation on final output.
    itn: bool,
    /// Optional shallow fusion during greedy RNN-T decoding, shared across sessions.
    biaser: Option<bias::Biaser>,
    /// Silero skips silent file regions and replaces blank-run endpoints with trailing silence.
    vad: Option<crate::vad::SileroVad>,
    /// Speech, silence and padding thresholds when VAD is enabled.
    vad_config: crate::vad::VadConfig,
    /// Default endpoint policy, overridable via WS `configure.endpoint_mode`.
    endpoint_mode: EndpointMode,
    endpoint_silence: super::EndpointSilence,
    /// Encoder window cap in 16 kHz samples. Longer windows trade stride cost for context.
    stream_max_window_samples: usize,
    /// Whether the INT8 quantized encoder is in use.
    int8: bool,
    /// At the cap, commit only consecutive hypotheses’ common prefix outside the
    /// revision horizon. When disabled, commit the entire live tail.
    stream_stable_prefix: bool,
    /// Bound ASR provider. Only automatic selection may fall back to CPU.
    execution_provider: String,
    /// Actual fixed-shape ANE encoder sessions select 30 s chunks instead of 24 s.
    ane_encoder: bool,
    /// Per-file triplet limit (default one). Extra batch slots use `try_checkout`
    /// to avoid deadlock between long files holding one slot each.
    file_window_concurrency: usize,
    /// Shared WeSpeaker pool. Only an explicit ANE export starts loading at boot.
    #[cfg(feature = "diarization-runtime")]
    speaker_encoder: Option<LazySpeakerEncoder>,
}

mod api;
mod channels;
mod config;
mod file_stream;
mod infer;
use infer::InferenceWindow;
#[cfg(test)]
#[path = "tests/live_probe/mod.rs"]
mod live_probe;
mod load;
#[cfg(any(test, feature = "__internals"))]
pub(crate) use load::LoadOptions;
#[cfg(test)]
pub(crate) use load::LoadedParts;
mod speech_admission;
mod stream;
#[cfg(test)]
mod tests;
mod transcribe;
mod words;
