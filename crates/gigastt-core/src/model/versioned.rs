//! Explicit versioned model-pack contracts, separate from legacy `ModelVariant`.
//!
//! The first profile admits only the exact qualified v4 RNN-T FP32 split
//! artifacts, not arbitrary graphs with self-declared hashes. This module
//! validates local bytes and selections; it does not create inference sessions.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::runtime::ExecutionProviderChoice;
use crate::sha256::{Sha256, hex_lower};

use super::{MANIFEST_FILE, ModelPrecision};

mod abi;
mod artifacts;
mod rnnt;
pub use abi::V4_RNNT_SPLIT_ABI;
use abi::tensor;
use artifacts::*;
mod ctc;
mod ctc_streaming;
pub use ctc::{CtcArtifactRole, CtcPackAbi, CtcPackDescriptor, QualifiedV4CtcPack, ctc_classes};
pub use ctc_streaming::{
    CtcStreamingArtifactRole, CtcStreamingPackDescriptor, QualifiedV4CtcStreamingPack,
};
mod multilingual;
mod multilingual_streaming;
pub use multilingual_streaming::{
    MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES, MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
    MultilingualStreamingPackDescriptor, QualifiedMultilingualStreamingPack,
    multilingual_streaming_graph_specs,
};
mod streaming;
pub use multilingual::{
    MultilingualV2PackDescriptor, QualifiedMultilingualV2Pack, multilingual_v2_abi,
};
pub use streaming::{
    QualifiedV4StreamingPack, StreamingArtifactRole, StreamingPackAbi, StreamingPackDescriptor,
    StreamingTensorSpec, V4_STREAMING_CONTEXTS_MS, V4_STREAMING_FRAME_SHIFT_SECONDS,
    V4_STREAMING_FRONT_CACHE_SHAPES, V4_STREAMING_LAYER_CACHE_SHAPES,
    V4_STREAMING_LEFT_CONTEXT_FRAMES, V4StreamContext,
};
#[cfg(v4_inference)]
pub(crate) use {
    ctc::VerifiedV4CtcGraph, ctc_streaming::VerifiedV4CtcStreamingGraph,
    multilingual::VerifiedMultilingualV2Graph,
    multilingual_streaming::VerifiedMultilingualStreamingGraph,
    streaming::VerifiedV4StreamingGraph,
};

const SCHEMA_VERSION: u32 = 1;
const MAX_DESCRIPTOR_BYTES: u64 = 64 * 1024;
const SOURCE_REPOSITORY: &str = "https://github.com/salute-developers/GigaAM";
const SOURCE_REVISION: &str = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d";
const MODEL_REPOSITORY: &str = "ai-sage/GigaAM-v4";
const MODEL_REVISION: &str = "9fe3ebf50c9e0cce5eed60d546938632238b6a96";
const CHECKPOINT_SHA256: &str = "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a";

/// Acoustic model generation, independent of the legacy variant names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum PackFamily {
    /// GigaAM v4 bilingual Zapformer.
    #[serde(rename = "gigaam_v4")]
    GigaamV4,
    /// GigaAM Multilingual-v2 language-conditioned Zapformer.
    #[serde(rename = "gigaam_multilingual_v2")]
    GigaamMultilingualV2,
}

/// Recognition head architecture in a versioned pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PackHead {
    /// Recurrent neural network transducer.
    Rnnt,
    /// Connectionist temporal classification.
    Ctc,
}
impl PackHead {
    /// Stable head selector for explicit versioned profiles.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rnnt => "rnnt",
            Self::Ctc => "ctc",
        }
    }
}

/// Independent output styles sharing the acoustic encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TranscriptStyle {
    /// Unformatted recognition output.
    Raw,
    /// End-to-end formatting with punctuation and casing.
    E2e,
}

impl TranscriptStyle {
    /// Stable explicit style name used by the public selection APIs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::E2e => "e2e",
        }
    }
}

impl std::str::FromStr for TranscriptStyle {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "raw" => Ok(Self::Raw),
            "e2e" => Ok(Self::E2e),
            _ => Err("v4 transcript style must be 'raw' or 'e2e'"),
        }
    }
}

/// Recognition mode. Streaming is a separate cached ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PackMode {
    /// Offline whole-utterance encoder context.
    FullContext,
    /// Native cached streaming (not admitted by the full-context profile).
    Streaming,
}

/// Versioned graph and token contract, not merely an ONNX filename convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum PackAbi {
    /// Qualified FP32 split encoder/predictor/joiner v4 RNN-T profile.
    #[serde(rename = "v4_rnnt_split_v1")]
    V4RnntSplitV1,
}

/// Tensor element types used by the qualified split ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorElement {
    /// IEEE float32.
    F32,
    /// Signed 64-bit integer.
    I64,
}

/// Semantic tensor dimension (the pack supports batch size one only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorAxis {
    /// Constant dimension.
    Fixed(usize),
    /// Batch dimension.
    Batch,
    /// Input log-mel sequence dimension.
    MelFrames,
    /// Encoder or joiner time dimension.
    Frames,
}

/// A named tensor in the semantic split contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec {
    /// Actual exported ONNX tensor name.
    pub name: &'static str,
    /// Element type.
    pub element: TensorElement,
    /// Ordered semantic axes, including the exact rank.
    pub axes: &'static [TensorAxis],
}

/// Qualified split ABI; the descriptor derives these invariants from its ABI
/// identifier instead of trusting redundant manifest declarations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitAbi {
    /// ONNX opset.
    pub opset: u32,
    /// PCM sample rate in Hz.
    pub sample_rate: usize,
    /// Mel channels.
    pub mel_bins: usize,
    /// FFT and window size in samples.
    pub fft_size: usize,
    /// Mel hop size in samples.
    pub hop_length: usize,
    /// Whether the acoustic frontend centers the STFT.
    pub center: bool,
    /// Encoder temporal subsampling factor.
    pub subsampling: usize,
    /// Actual encoder feature width.
    pub encoder_channels: usize,
    /// Predictor hidden-state width.
    pub predictor_hidden: usize,
    /// Predictor recurrent-layer count.
    pub predictor_layers: usize,
    /// Separate tokenizer format for each head.
    pub tokenizer_format: &'static str,
    /// SentencePiece vocabulary size excluding blank.
    pub vocabulary_pieces: usize,
    /// RNN-T blank label (also the fresh predictor input).
    pub blank_id: usize,
    /// Author maximum symbols per encoder frame.
    pub max_symbols_per_step: usize,
    /// Qualified joiner scoring-window size.
    pub joiner_window: usize,
    /// Maximum validated batch size, regardless of dynamic ONNX dimensions.
    pub max_batch_size: usize,
    /// Encoder input tensors.
    pub encoder_inputs: &'static [TensorSpec],
    /// Encoder output tensors.
    pub encoder_outputs: &'static [TensorSpec],
    /// Predictor input tensors (including recurrent state).
    pub decoder_inputs: &'static [TensorSpec],
    /// Predictor output tensors (including updated state).
    pub decoder_outputs: &'static [TensorSpec],
    /// Joiner inputs.
    pub joint_inputs: &'static [TensorSpec],
    /// Joiner output (log-softmax, not fused token IDs).
    pub joint_outputs: &'static [TensorSpec],
    /// Session-owned encoder cache tensors; empty for full context.
    pub encoder_cache: &'static [TensorSpec],
}

use TensorAxis::{Batch, Fixed, Frames, MelFrames};
use TensorElement::{F32, I64};

/// Logical artifact roles. Equal tensor shapes do not make independent heads
/// interchangeable: the release profile pins each role separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArtifactRole {
    /// Shared acoustic encoder.
    Encoder,
    /// Raw predictor.
    RawDecoder,
    /// Raw joiner.
    RawJoint,
    /// Raw SentencePiece model.
    RawTokenizer,
    /// End-to-end predictor.
    E2eDecoder,
    /// End-to-end joiner.
    E2eJoint,
    /// End-to-end SentencePiece model.
    E2eTokenizer,
}

#[derive(Clone, Copy)]
struct ArtifactPin<'a> {
    role: ArtifactRole,
    bytes: u64,
    sha256: &'a str,
}

/// Authority and integrity declaration for one artifact.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PackArtifact {
    /// Safe, relative basename in the pack directory.
    pub file: String,
    /// Exact byte length.
    pub bytes: u64,
    /// Lowercase SHA-256 digest.
    pub sha256: String,
}

/// Exact upstream origins of the qualified checkpoint and exporter.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PackProvenance {
    /// Official upstream source repository.
    pub source_repository: String,
    /// Immutable exporter/source commit.
    pub source_revision: String,
    /// Official model repository identifier.
    pub model_repository: String,
    /// Immutable model revision.
    pub model_revision: String,
    /// SHA-256 of the original safetensors checkpoint.
    pub checkpoint_sha256: String,
    /// Upstream weight/source license identifier.
    pub license: String,
}

/// Parsed explicit versioned `manifest.toml`. Parsing verifies the descriptor
/// contract; only [`Self::validate_in_dir`] verifies qualified artifact bytes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct VersionedPackDescriptor {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Model generation.
    pub family: PackFamily,
    /// Recognition algorithm.
    pub head: PackHead,
    /// Both independent output styles, irrespective of ordering.
    pub styles: Vec<TranscriptStyle>,
    /// Declared recognition mode.
    pub mode: PackMode,
    /// Declared encoder precision.
    pub precision: ModelPrecision,
    /// Explicit execution provider (CPU only in this profile).
    pub provider: String,
    /// Semantic graph contract.
    pub abi: PackAbi,
    /// Exact model and exporter identity.
    pub provenance: PackProvenance,
    /// All required artifact roles, including the unselected head.
    pub artifacts: BTreeMap<ArtifactRole, PackArtifact>,
    /// External ONNX data inventory; must be empty for this self-contained profile.
    #[serde(default)]
    pub external_data: Vec<PackArtifact>,
}

/// Validation snapshot of the exact qualified CPU FP32 v4 split pack.
///
/// This is not an inference session or a guarantee about future mutable disk
/// contents. A later loader must consume unchanged, verified artifact bytes.
#[derive(Debug)]
pub struct QualifiedV4Pack {
    descriptor: VersionedPackDescriptor,
    dir: PathBuf,
    identity: String,
}

/// Explicit selection to validate against a qualified pack, not an execution
/// request. There is no automatic provider, precision, or style fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PackSelection {
    /// Selected transcript style.
    pub style: TranscriptStyle,
    /// Recognition mode.
    pub mode: PackMode,
    /// Requested precision.
    pub precision: ModelPrecision,
    /// Explicit provider choice.
    pub provider: ExecutionProviderChoice,
    /// Input batch size.
    pub batch_size: usize,
}

/// Paths and cache identity for a validated style. The identity includes the
/// complete pack (both heads), not merely the selected encoder or head.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct V4HeadFiles {
    /// Shared acoustic encoder path.
    pub encoder: PathBuf,
    /// Selected style predictor path.
    pub decoder: PathBuf,
    /// Selected style joiner path.
    pub joint: PathBuf,
    /// Selected style SentencePiece model path.
    pub tokenizer: PathBuf,
    /// Content identity of the whole pack plus explicit style.
    pub cache_identity: String,
}

#[cfg(v4_inference)]
pub(crate) struct VerifiedV4Graph {
    role: ArtifactRole,
    bytes: Vec<u8>,
}
#[cfg(test)]
mod tests;
