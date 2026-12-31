//! Explicit qualified cached v4 streaming pack; full-context and legacy loaders
//! do not admit this separate ABI.

#[cfg(any(test, v4_ort))]
use super::read_artifact_bytes;
use super::{
    CHECKPOINT_SHA256, MAX_DESCRIPTOR_BYTES, MODEL_REPOSITORY, MODEL_REVISION, PackArtifact,
    PackFamily, PackHead, PackMode, PackProvenance, SCHEMA_VERSION, TensorElement, TranscriptStyle,
    both_styles, pack_identity, read_manifest_text,
};
#[cfg(test)]
use super::{SOURCE_REPOSITORY, SOURCE_REVISION};
use crate::model::ModelPrecision;
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use artifacts::STREAMING_ROLES;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[path = "streaming_abi.rs"]
mod abi;
mod artifacts;
pub use abi::{V4_STREAMING_FRONT_CACHE_SHAPES, V4_STREAMING_LAYER_CACHE_SHAPES};
use artifacts::{STREAMING_PINS, StreamingPin};

/// Only the three qualified native future contexts are available.
pub const V4_STREAMING_CONTEXTS_MS: &[u16] = &[160, 320, 640];
/// Fixed left cache length in 40ms encoder frames.
pub const V4_STREAMING_LEFT_CONTEXT_FRAMES: usize = 32;
/// Qualified fixed streaming timestamp interval (seconds per encoder frame).
pub const V4_STREAMING_FRAME_SHIFT_SECONDS: f64 = 0.04;

/// Both v4 streaming heads use the same encoder cache geometry.
pub(super) fn valid_cache_context(future: &[u16], left: usize, schema: &str) -> bool {
    future == V4_STREAMING_CONTEXTS_MS
        && left == V4_STREAMING_LEFT_CONTEXT_FRAMES
        && schema == "v4_zapformer_cache_v1"
}

/// Explicit native future-context selection. Changing it resets the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum V4StreamContext {
    /// 160ms (4 encoder frames).
    Ms160,
    /// 320ms (8 encoder frames).
    Ms320,
    /// 640ms (16 encoder frames).
    Ms640,
}
impl V4StreamContext {
    /// Reject any context not measured by the qualified profile.
    pub fn from_millis(ms: u16) -> Result<Self> {
        match ms {
            160 => Ok(Self::Ms160),
            320 => Ok(Self::Ms320),
            640 => Ok(Self::Ms640),
            _ => {
                anyhow::bail!("unsupported v4 streaming future context: require 160, 320 or 640ms")
            }
        }
    }
    /// Configured future context in milliseconds.
    pub const fn future_context_ms(self) -> u16 {
        match self {
            Self::Ms160 => 160,
            Self::Ms320 => 320,
            Self::Ms640 => 640,
        }
    }
    /// Number of 40ms encoder frames per admission block.
    pub const fn context_frames(self) -> usize {
        self.future_context_ms() as usize / 40
    }
    /// Number of mel frames per admission block.
    pub const fn mel_block(self) -> usize {
        self.context_frames() * 4
    }
}

/// Separate cached-streaming ABI (not a full-context encoder profile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum StreamingPackAbi {
    /// Official dynamic CPU FP32 split frontend, step and both RNNT heads.
    #[serde(rename = "v4_rnnt_streaming_split_v1")]
    V4RnntStreamingSplitV1,
}

/// Exact exported tensor metadata. `-1` denotes a symbolic ONNX dimension;
/// actual physical batch/cache/sequence shapes are separately checked at run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingTensorSpec {
    /// Actual ONNX outlet name (and required order in the surrounding list).
    pub name: &'static str,
    /// Exact tensor element type.
    pub element: TensorElement,
    /// Exported metadata axes, including exact rank.
    pub shape: &'static [i64],
}

/// Role-specific pinned graph, tokenizer and official metadata bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamingArtifactRole {
    /// Stateful acoustic subsampling frontend graph.
    Frontend,
    /// Stateful cached encoder step graph.
    Step,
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
    /// Official streaming state manifest, provenance only.
    OfficialStateManifest,
    /// Identical official named manifest alias, provenance only.
    OfficialManifestAlias,
    /// Official saved model configuration, provenance only.
    OfficialSavedConfig,
}
impl StreamingArtifactRole {
    /// Predictor, joiner and tokenizer for the selected streaming style.
    pub(crate) fn for_style(style: TranscriptStyle) -> (Self, Self, Self) {
        use StreamingArtifactRole::*;
        match style {
            TranscriptStyle::Raw => (RawDecoder, RawJoint, RawTokenizer),
            TranscriptStyle::E2e => (E2eDecoder, E2eJoint, E2eTokenizer),
        }
    }

    /// Stable role name in descriptors/content identities.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::Step => "step",
            Self::RawDecoder => "raw_decoder",
            Self::RawJoint => "raw_joint",
            Self::RawTokenizer => "raw_tokenizer",
            Self::E2eDecoder => "e2e_decoder",
            Self::E2eJoint => "e2e_joint",
            Self::E2eTokenizer => "e2e_tokenizer",
            Self::OfficialStateManifest => "official_state_manifest",
            Self::OfficialManifestAlias => "official_manifest_alias",
            Self::OfficialSavedConfig => "official_saved_config",
        }
    }
    /// Trusted exact exported input/output metadata for graph roles only.
    pub const fn graph_specs(
        self,
    ) -> Option<(
        &'static [StreamingTensorSpec],
        &'static [StreamingTensorSpec],
    )> {
        match self {
            Self::Frontend => Some((abi::FRONTEND_INPUTS, abi::FRONTEND_OUTPUTS)),
            Self::Step => Some((abi::STEP_INPUTS, abi::STEP_OUTPUTS)),
            Self::RawDecoder | Self::E2eDecoder => {
                Some((abi::DECODER_INPUTS, abi::DECODER_OUTPUTS))
            }
            Self::RawJoint | Self::E2eJoint => Some((abi::JOINT_INPUTS, abi::JOINT_OUTPUTS)),
            _ => None,
        }
    }
}

/// Strict explicit streaming descriptor. The full-context descriptor parser
/// is intentionally a different type and rejects this manifest.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct StreamingPackDescriptor {
    /// Manifest schema.
    pub schema_version: u32,
    /// GigaAM v4 only.
    pub family: PackFamily,
    /// RNN-T only.
    pub head: PackHead,
    /// Both raw and e2e styles must be present.
    pub styles: Vec<TranscriptStyle>,
    /// Native streaming only.
    pub mode: PackMode,
    /// FP32 only.
    pub precision: ModelPrecision,
    /// Explicit CPU provider only.
    pub provider: String,
    /// Distinct cached streaming graph ABI.
    pub abi: StreamingPackAbi,
    /// Exact qualified supported contexts, in canonical order.
    pub future_context_ms: Vec<u16>,
    /// Exact cache left-context length.
    pub left_context_frames: usize,
    /// Trusted in-code state schema identifier; not arbitrary cache shapes.
    pub state_schema: String,
    /// Exact upstream source and checkpoint provenance.
    pub provenance: PackProvenance,
    /// Complete role-specific artifact declarations (both heads and metadata).
    pub artifacts: BTreeMap<StreamingArtifactRole, PackArtifact>,
    /// External ONNX data is not supported.
    #[serde(default)]
    pub external_data: Vec<PackArtifact>,
}
impl StreamingPackDescriptor {
    /// Parse the strict local descriptor, without accessing artifact files.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "versioned streaming pack manifest is too large"
        );
        let value: Self =
            toml::from_str(text).context("invalid versioned streaming model pack manifest")?;
        value.validate_profile()?;
        Ok(value)
    }
    /// Load a regular bounded `manifest.toml`; no fallback.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::parse(&read_manifest_text(dir)?)
    }
    fn validate_profile(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION
                && (self.family, self.head) == super::V4_RNNT
                && self.abi == StreamingPackAbi::V4RnntStreamingSplitV1,
            "unsupported streaming pack family/head/ABI/schema"
        );
        ensure!(
            self.mode == PackMode::Streaming && super::cpu_fp32(self.precision, &self.provider),
            "only the explicit CPU FP32 v4 cached streaming profile is qualified"
        );
        ensure!(
            both_styles(&self.styles),
            "streaming pack requires both distinct raw and e2e styles"
        );
        ensure!(
            valid_cache_context(
                &self.future_context_ms,
                self.left_context_frames,
                &self.state_schema
            ),
            "unsupported v4 streaming context or state schema"
        );
        ensure!(
            self.provenance
                .matches(MODEL_REPOSITORY, MODEL_REVISION, CHECKPOINT_SHA256),
            "unqualified v4 streaming source/checkpoint provenance"
        );
        ensure!(
            self.external_data.is_empty(),
            "external ONNX data is not qualified by the streaming profile"
        );
        self.validate_artifacts()
    }

    /// Verify fixed release pins and actual bytes of all eleven local roles.
    /// No network, runtime creation, legacy fallback or caller trust roots.
    pub fn validate_in_dir(&self, dir: &Path) -> Result<QualifiedV4StreamingPack> {
        self.validate_with_pins(dir, &STREAMING_PINS)
    }
    fn validate_with_pins(
        &self,
        dir: &Path,
        pins: &[StreamingPin<'_>],
    ) -> Result<QualifiedV4StreamingPack> {
        self.validate_profile()?;
        let dir = dir
            .canonicalize()
            .context("streaming model pack directory is unavailable")?;
        ensure!(dir.is_dir(), "streaming model pack path is not a directory");
        self.verify_artifacts(&dir, pins)?;
        Ok(QualifiedV4StreamingPack {
            descriptor: self.clone(),
            dir,
            identity: self.content_identity(),
        })
    }
    fn content_identity(&self) -> String {
        pack_identity(
            b"gigastt/versioned-pack/schema-1/gigaam-v4/rnnt/raw+e2e/streaming/fp32/cpu/v4-rnnt-streaming-split-v1/160+320+640/left32/v4-zapformer-cache-v1",
            &self.provenance,
            self.artifacts.iter().map(|(role, artifact)| (role.as_str(), artifact)),
        )
    }
}

/// Validation snapshot of the exact local streaming pack, distinct from a
/// full-context pack or an inference session. Consumers reverify actual bytes.
#[derive(Debug)]
pub struct QualifiedV4StreamingPack {
    descriptor: StreamingPackDescriptor,
    dir: PathBuf,
    identity: String,
}
impl QualifiedV4StreamingPack {
    /// Load and verify all local qualified byte artifacts.
    pub fn load(dir: &Path) -> Result<Self> {
        StreamingPackDescriptor::load(dir)?.validate_in_dir(dir)
    }
    /// Immutable verified descriptor.
    pub fn descriptor(&self) -> &StreamingPackDescriptor {
        &self.descriptor
    }
    /// Whole-pack identity includes context/state ABI and both heads.
    pub fn identity(&self) -> &str {
        &self.identity
    }
    #[cfg(any(test, v4_ort))]
    pub(crate) fn read_tokenizer_bytes(&self, style: TranscriptStyle) -> Result<Vec<u8>> {
        let (_, _, tokenizer) = StreamingArtifactRole::for_style(style);
        self.read_verified_bytes(tokenizer)
    }
    #[cfg(v4_ort)]
    pub(crate) fn read_graph_bytes(
        &self,
        role: StreamingArtifactRole,
    ) -> Result<VerifiedV4StreamingGraph> {
        ensure!(
            role.graph_specs().is_some(),
            "streaming metadata/tokenizer role is not an ONNX graph"
        );
        Ok(VerifiedV4StreamingGraph {
            role,
            bytes: self.read_verified_bytes(role)?,
        })
    }
    #[cfg(any(test, v4_ort))]
    fn read_verified_bytes(&self, role: StreamingArtifactRole) -> Result<Vec<u8>> {
        let artifact = self
            .descriptor
            .artifacts
            .get(&role)
            .context("missing validated streaming artifact")?;
        read_artifact_bytes(&self.dir.join(&artifact.file), artifact)
    }
    /// Canonical directory where the qualified pack was validated.
    pub fn directory(&self) -> &Path {
        &self.dir
    }
}

#[cfg(v4_ort)]
pub(crate) struct VerifiedV4StreamingGraph {
    role: StreamingArtifactRole,
    bytes: Vec<u8>,
}
#[cfg(v4_ort)]
impl VerifiedV4StreamingGraph {
    pub(crate) fn role(&self) -> StreamingArtifactRole {
        self.role
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
mod tests;
