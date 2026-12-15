//! Explicit, independently qualified Multilingual-v2 FP32 full-context engine.

use super::{
    AnyResult, AtomicBool, Head, Mutex, Path, RuntimeSession, V4DualTranscription, V4Frontend,
    V4Pcm, V4Tokenizer, V4Transcription, acquire_request_slot, decode, model_error,
    native_features,
};
use crate::error::GigasttError;
use crate::inference::v4::LanguageHint;
use crate::model::{ArtifactRole, QualifiedMultilingualV2Pack, TranscriptStyle};
use crate::runtime::load_multilingual_cpu;

/// Explicit local batch-one Multilingual-v2 split RNNT with one CPU thread.
///
/// The two styles share a single encoder and have separate tokenizer/predictor/
/// joiner state. Only local verified FP32 artifacts and the qualified MKL
/// frontend are accepted. This engine does not stream, detect languages,
/// download models, or fall back to a legacy or bilingual model.
pub struct MultilingualV2Engine {
    frontend: V4Frontend,
    encoder: Box<dyn RuntimeSession>,
    raw: Head,
    e2e: Head,
    request: Mutex<()>,
    pack_identity: String,
}

impl MultilingualV2Engine {
    /// Verify and load an explicit local split pack and MKL runtime directory.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedMultilingualV2Pack::load(pack_dir)
            .map_err(|error| model_error(pack_dir.display().to_string(), error))?;
        Self::from_pack_with_runtime(&pack, mkl_runtime_dir)
    }

    /// Create sessions from the exact graph and external-data bytes reverified
    /// at consumption. ONNX Runtime is never given an artifact directory.
    pub fn from_pack(
        pack: &QualifiedMultilingualV2Pack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        Self::from_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_pack_with_runtime(
        pack: &QualifiedMultilingualV2Pack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            let encoder = load_multilingual_cpu(pack.read_graph_bytes(ArtifactRole::Encoder)?)?;
            let load_head = |style, decoder, joint| -> AnyResult<Head> {
                Ok(Head {
                    tokenizer: V4Tokenizer::from_multilingual_v2_pack(pack, style)?,
                    predictor: load_multilingual_cpu(pack.read_graph_bytes(decoder)?)?,
                    joiner: load_multilingual_cpu(pack.read_graph_bytes(joint)?)?,
                })
            };
            Ok(Self {
                frontend,
                encoder,
                raw: load_head(
                    TranscriptStyle::Raw,
                    ArtifactRole::RawDecoder,
                    ArtifactRole::RawJoint,
                )?,
                e2e: load_head(
                    TranscriptStyle::E2e,
                    ArtifactRole::E2eDecoder,
                    ArtifactRole::E2eJoint,
                )?,
                request: Mutex::new(()),
                pack_identity: pack.identity().to_owned(),
            })
        };
        load().map_err(|e| {
            model_error(
                format!("qualified Multilingual-v2 pack {}", pack.identity()),
                e,
            )
        })
    }

    /// Content identity of the full pack, including both style heads and weights.
    pub fn pack_identity(&self) -> &str {
        &self.pack_identity
    }

    /// Recognize one style over a finite mono 16 kHz input (20 ms to 30 s).
    /// Cancelled requests return no transcript; live ONNX calls are not preempted.
    pub fn transcribe(
        &self,
        input: V4Pcm<'_>,
        style: TranscriptStyle,
        language: LanguageHint,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let _slot = acquire_request_slot(&self.request, cancel)?;
        let features = native_features(&self.frontend, input, cancel)?;
        let encoded = decode::encode_multilingual(
            self.encoder.as_ref(),
            features.values,
            &features.grid,
            language,
            cancel,
        )?;
        let head = match style {
            TranscriptStyle::Raw => &self.raw,
            TranscriptStyle::E2e => &self.e2e,
        };
        head.decode_multilingual(&encoded, features.grid, cancel)
    }

    /// Recognize both independent styles with one conditioned acoustic encode.
    pub fn transcribe_both(
        &self,
        input: V4Pcm<'_>,
        language: LanguageHint,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4DualTranscription, GigasttError> {
        let _slot = acquire_request_slot(&self.request, cancel)?;
        let features = native_features(&self.frontend, input, cancel)?;
        #[cfg(test)]
        let feature_values = features.values.clone();
        let encoded = decode::encode_multilingual(
            self.encoder.as_ref(),
            features.values,
            &features.grid,
            language,
            cancel,
        )?;
        let raw = self
            .raw
            .decode_multilingual(&encoded, features.grid, cancel)?;
        let e2e = self
            .e2e
            .decode_multilingual(&encoded, features.grid, cancel)?;
        decode::check_cancel(cancel)?;
        Ok(V4DualTranscription {
            raw,
            e2e,
            #[cfg(test)]
            encoded: encoded.data,
            #[cfg(test)]
            features: feature_values,
        })
    }
}
