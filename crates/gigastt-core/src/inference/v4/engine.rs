//! Explicit full-context GigaAM v4 split engine, independent of legacy Engine.

use anyhow::Result as AnyResult;
use parking_lot::{Mutex, MutexGuard};
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use std::{ops::Range, path::Path};

use super::{
    LanguageHint, V4Features, V4FrameGrid, V4Frontend, V4Pcm, V4Tokenizer,
    encoder::{Encoded, Encoder},
    frontend::validate_pcm,
    session::check_cancel,
};
use crate::error::GigasttError;
use crate::model::{ArtifactRole, QualifiedV4Pack, TranscriptStyle};
use crate::runtime::{RuntimeSession, ort::v4::load_verified_cpu};
use crate::transcript::{WordInfo, aggregate_confidence};

pub(super) mod ctc;
mod words;
pub use ctc::{V4CtcDualTranscription, V4CtcEngine, V4CtcTranscription};
pub(super) use words::word_confidence;
pub(super) mod rnnt;
mod vad_file;
pub use vad_file::V4VadTranscription;
mod multilingual;
pub use multilingual::MultilingualV2Engine;
#[cfg(feature = "file-decode")]
mod file;

pub(super) fn inference_error(source: anyhow::Error) -> GigasttError {
    GigasttError::Inference {
        source: source.into_boxed_dyn_error(),
    }
}
pub(super) fn model_error(path: String, source: anyhow::Error) -> GigasttError {
    GigasttError::ModelLoad {
        path,
        source: Some(source.into_boxed_dyn_error()),
    }
}

/// Metadata for an emitted nonblank v4 token.
#[derive(Debug, Clone, PartialEq)]
pub struct V4Token {
    /// Exact ID in the selected head’s vocabulary (blank is never emitted).
    pub id: usize,
    /// Zero-based encoder frame on the full-context utterance or absolute streaming grid.
    pub frame: usize,
    /// Selected-label probability `exp(log_softmax)` computed in f64.
    /// Not a calibrated probability of transcript correctness.
    pub confidence: f64,
}

/// An explicit v4 single-style result, retaining author's literal decoded
/// text separately from its author-style word grouping.
#[derive(Debug, Clone)]
pub struct V4Transcription {
    /// Independently selected raw or e2e head.
    pub style: TranscriptStyle,
    /// Exact SentencePiece sequence decode (no extra punctuation/ITN).
    pub text: String,
    /// All emitted nonblank tokens with frames and model probabilities.
    pub tokens: Vec<V4Token>,
    /// Author-style word groups with intervals bounded by spoken pieces.
    /// Confidence is gigastt's mean selected token confidence per group;
    /// the author's public text API does not expose confidence.
    pub words: Vec<WordInfo>,
    /// Physical/valid sample, mel and encoder geometry, checked at runtime.
    pub grid: V4FrameGrid,
    /// Valid audio duration in seconds.
    pub duration_s: f64,
    /// Duration-weighted confidence, absent when no word groups are emitted.
    pub confidence: Option<f32>,
    #[cfg(test)]
    trace: rnnt::Trace,
    #[cfg(test)]
    word_spans: Vec<Range<usize>>,
    #[cfg(all(test, not(miri)))]
    expected_spoken: Vec<bool>,
}

/// Both independent output styles from a single shared acoustic encoder call.
#[derive(Debug, Clone)]
pub struct V4DualTranscription {
    /// Exact unformatted raw output.
    pub raw: V4Transcription,
    /// Exact formatted end-to-end output.
    pub e2e: V4Transcription,
    #[cfg(test)]
    encoded: Vec<f32>,
    #[cfg(test)]
    features: Vec<f32>,
}

pub(super) struct Head {
    pub(super) tokenizer: V4Tokenizer,
    pub(super) predictor: Box<dyn RuntimeSession>,
    pub(super) joiner: Box<dyn RuntimeSession>,
}
impl Head {
    fn load_pair(
        tokenizer: impl Fn(TranscriptStyle) -> AnyResult<V4Tokenizer>,
        session: impl Fn(ArtifactRole) -> AnyResult<Box<dyn RuntimeSession>>,
    ) -> AnyResult<[Self; 2]> {
        let load = |style| -> AnyResult<Self> {
            let (predictor, joiner, _) = ArtifactRole::for_style(style);
            Ok(Self {
                tokenizer: tokenizer(style)?,
                predictor: session(predictor)?,
                joiner: session(joiner)?,
            })
        };
        Ok([load(TranscriptStyle::Raw)?, load(TranscriptStyle::E2e)?])
    }

    pub(super) fn rnnt(&self, multilingual: Option<TranscriptStyle>) -> rnnt::Rnnt<'_> {
        rnnt::Rnnt {
            predict: self.predictor.as_ref(),
            join: self.joiner.as_ref(),
            multilingual,
        }
    }
    fn decode(
        &self,
        encoded: &Encoded,
        grid: V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let trajectory = self.rnnt(None).run(encoded, cancel)?;
        self.finish(trajectory, grid, cancel)
    }
    fn decode_multilingual(
        &self,
        encoded: &Encoded,
        grid: V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let trajectory = self
            .rnnt(Some(self.tokenizer.style()))
            .run(encoded, cancel)?;
        self.finish(trajectory, grid, cancel)
    }
    fn finish(
        &self,
        trajectory: rnnt::Trajectory,
        grid: V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let ids: Vec<usize> = trajectory.tokens.iter().map(|t| t.id).collect();
        let text = self.tokenizer.decode(&ids).map_err(inference_error)?;
        let pieces = ids
            .iter()
            .map(|&id| self.tokenizer.id_to_piece(id))
            .collect::<AnyResult<Vec<_>>>()
            .map_err(inference_error)?;
        let (words, _word_spans) =
            words::rnnt_words(&pieces, &trajectory.tokens, &grid).map_err(inference_error)?;
        let confidence = aggregate_confidence(&words);
        check_cancel(cancel)?;
        Ok(V4Transcription {
            style: self.tokenizer.style(),
            text,
            tokens: trajectory.tokens,
            words,
            grid,
            duration_s: grid.valid_samples() as f64 / 16_000.0,
            confidence,
            #[cfg(test)]
            trace: trajectory.trace,
            #[cfg(test)]
            word_spans: _word_spans,
            #[cfg(all(test, not(miri)))]
            expected_spoken: pieces
                .iter()
                .map(|piece| words::is_spoken_piece(piece))
                .collect(),
        })
    }
}

/// Explicit local GigaAM v4 FP32 CPU full-context engine.
///
/// This is separate from the legacy `Engine`. Exactly one acoustic encoder
/// and each style's own predictor/joiner/tokenizer are loaded. One synchronous
/// request owns the engine slot at a time; all predictor state is local to
/// that request. There is no streaming, download, legacy graph cache, or
/// automatic provider/model/precision fallback.
pub struct V4Engine {
    frontend: V4Frontend,
    encoder: Box<dyn RuntimeSession>,
    raw: Head,
    e2e: Head,
    request: Mutex<()>,
    pack_identity: String,
}

impl V4Engine {
    /// Load the exact local versioned pack and explicit qualified MKL runtime.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedV4Pack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack_with_runtime(&pack, mkl_runtime_dir)
    }
    /// Build from a validated pack snapshot. The tokenizer and graph bytes are
    /// reverified at their actual parser/session boundary. The encoder bytes
    /// are loaded from memory, not a later unverified path open.
    pub fn from_pack(pack: &QualifiedV4Pack, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::from_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_pack_with_runtime(
        pack: &QualifiedV4Pack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            let session =
                |role| -> AnyResult<_> { Ok(load_verified_cpu(pack.read_graph_bytes(role)?)?) };
            let encoder = session(ArtifactRole::Encoder)?;
            let [raw, e2e] = Head::load_pair(|style| V4Tokenizer::from_pack(pack, style), session)?;
            Ok(Self {
                frontend,
                encoder,
                raw,
                e2e,
                request: Mutex::new(()),
                pack_identity: pack.identity().to_owned(),
            })
        };
        load().map_err(|e| model_error(format!("qualified v4 pack {}", pack.identity()), e))
    }
    /// Identity of all verified pack artifacts, independent of local filenames.
    pub fn pack_identity(&self) -> &str {
        &self.pack_identity
    }

    fn acquire(&self, cancel: Option<&AtomicBool>) -> Result<MutexGuard<'_, ()>, GigasttError> {
        acquire_request_slot(&self.request, cancel)
    }

    fn decode_both(
        &self,
        values: Vec<f32>,
        grid: V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4DualTranscription, GigasttError> {
        #[cfg(test)]
        let features = values.clone();
        let encoded = Encoder::Bilingual(self.encoder.as_ref()).run(values, &grid, cancel)?;
        let raw = self.raw.decode(&encoded, grid, cancel)?;
        let e2e = self.e2e.decode(&encoded, grid, cancel)?;
        check_cancel(cancel)?;
        Ok(V4DualTranscription {
            raw,
            e2e,
            #[cfg(test)]
            encoded: encoded.data,
            #[cfg(test)]
            features,
        })
    }
    /// Recognize a single explicitly selected style. Cancellation is
    /// cooperative: it is checked while waiting for the slot and before and
    /// after each native call; in-flight native inference is not preempted.
    /// Cancelled requests return no transcript or partial state.
    pub fn transcribe(
        &self,
        input: V4Pcm<'_>,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let _slot = self.acquire(cancel)?;
        self.transcribe_in_slot(input, style, cancel)
    }

    fn transcribe_in_slot(
        &self,
        input: V4Pcm<'_>,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let V4Features { values, grid, .. } = native_features(&self.frontend, input, cancel)?;
        let encoded = Encoder::Bilingual(self.encoder.as_ref()).run(values, &grid, cancel)?;
        let head = match style {
            TranscriptStyle::Raw => &self.raw,
            TranscriptStyle::E2e => &self.e2e,
        };
        head.decode(&encoded, grid, cancel)
    }
    /// Recognize both styles using a single acoustic encoder run. No partial
    /// raw result is returned if cancellation interrupts the second head.
    pub fn transcribe_both(
        &self,
        input: V4Pcm<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4DualTranscription, GigasttError> {
        let _slot = self.acquire(cancel)?;
        let features = native_features(&self.frontend, input, cancel)?;
        self.decode_both(features.values, features.grid, cancel)
    }
}

fn native_features(
    frontend: &V4Frontend,
    input: V4Pcm<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<V4Features, GigasttError> {
    check_cancel(cancel)?;
    let grid = validate_pcm(input.samples, input.valid_samples).map_err(|e| {
        GigasttError::InvalidAudio {
            reason: format!("{e:#}"),
        }
    })?;
    let result = frontend.compute_on_grid(input.samples, grid);
    check_cancel(cancel)?;
    result.map_err(inference_error)
}

pub(super) fn acquire_request_slot<'a>(
    request: &'a Mutex<()>,
    cancel: Option<&AtomicBool>,
) -> Result<MutexGuard<'a, ()>, GigasttError> {
    loop {
        check_cancel(cancel)?;
        if let Some(guard) = request.try_lock_for(Duration::from_millis(10)) {
            check_cancel(cancel)?;
            return Ok(guard);
        }
    }
}

#[cfg(all(test, not(miri)))]
#[path = "engine/tests/multilingual_oracle.rs"]
mod multilingual_oracle;
#[cfg(all(test, not(miri)))]
#[path = "engine/tests/oracle.rs"]
mod oracle;
#[cfg(all(test, not(miri)))]
mod tests;
