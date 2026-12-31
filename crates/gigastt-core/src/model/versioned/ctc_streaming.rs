//! Pinned official dynamic FP32 CTC streaming profile.
use super::ctc::{CHECKPOINT_SHA256, MODEL_REVISION};
use super::streaming::valid_cache_context;
use super::{
    MAX_DESCRIPTOR_BYTES, MODEL_REPOSITORY, PackArtifact, PackFamily, PackHead, PackMode,
    PackProvenance, SCHEMA_VERSION, StreamingArtifactRole, StreamingTensorSpec, TensorElement,
    TranscriptStyle, both_styles, ctc_classes, pack_identity, read_artifact_bytes,
    read_manifest_text, valid_basename, verify_artifact,
};
#[cfg(test)]
use super::{SOURCE_REPOSITORY, SOURCE_REVISION};
use crate::model::ModelPrecision;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// Native batch-one cached CTC FP32 artifact roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CtcStreamingArtifactRole {
    /// Acoustic subsampling frontend.
    Frontend,
    /// Cached encoder.
    Step,
    /// Raw CTC head.
    RawCtc,
    /// Formatted CTC head.
    E2eCtc,
    /// Official state manifest, provenance only.
    OfficialStateManifest,
    /// Official manifest alias, provenance only.
    OfficialManifestAlias,
    /// Official configuration, provenance only.
    OfficialSavedConfig,
}
impl CtcStreamingArtifactRole {
    /// Stable role spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::Step => "step",
            Self::RawCtc => "raw_ctc",
            Self::E2eCtc => "e2e_ctc",
            Self::OfficialStateManifest => "official_state_manifest",
            Self::OfficialManifestAlias => "official_manifest_alias",
            Self::OfficialSavedConfig => "official_saved_config",
        }
    }
    /// Actual qualified ONNX metadata. Physical output shape is checked at run.
    pub const fn graph_specs(
        self,
    ) -> Option<(
        &'static [StreamingTensorSpec],
        &'static [StreamingTensorSpec],
    )> {
        const INPUT: &[StreamingTensorSpec] = &[StreamingTensorSpec {
            name: "encoded",
            element: TensorElement::F32,
            shape: &[-1, 768, -1],
        }];
        const RAW: &[StreamingTensorSpec] = &[StreamingTensorSpec {
            name: "log_probs",
            element: TensorElement::F32,
            shape: &[-1, -1, 61],
        }];
        const E2E: &[StreamingTensorSpec] = &[StreamingTensorSpec {
            name: "log_probs",
            element: TensorElement::F32,
            shape: &[-1, -1, 146],
        }];
        match self {
            Self::Frontend => StreamingArtifactRole::Frontend.graph_specs(),
            Self::Step => StreamingArtifactRole::Step.graph_specs(),
            Self::RawCtc => Some((INPUT, RAW)),
            Self::E2eCtc => Some((INPUT, E2E)),
            _ => None,
        }
    }
}

const PINS: [(CtcStreamingArtifactRole, u64, &str); 7] = [
    (
        CtcStreamingArtifactRole::Frontend,
        3_228_802,
        "762ef12ec156800fa0c9bc35a5646cb6042fae2c00f66a035bb16aeae92e2712",
    ),
    (
        CtcStreamingArtifactRole::Step,
        948_135_257,
        "0de22214c7731879c5d6772137c08c631151d8589c3cf02355faa4f81063b96b",
    ),
    (
        CtcStreamingArtifactRole::RawCtc,
        188_265,
        "ab41d2d5188ca24fe15d69533306f74bd725bd318e3a90ba978d83a3936be10f",
    ),
    (
        CtcStreamingArtifactRole::E2eCtc,
        449_728,
        "e678c6373d389176a908c625c0ceaa97b5ff95091e671b5e69a8cc589972d1be",
    ),
    (
        CtcStreamingArtifactRole::OfficialStateManifest,
        6_261,
        "da4309ebe4832f3de688ca5db2098ec087a11b410d784d369421f2f82b1c3c90",
    ),
    (
        CtcStreamingArtifactRole::OfficialManifestAlias,
        6_261,
        "da4309ebe4832f3de688ca5db2098ec087a11b410d784d369421f2f82b1c3c90",
    ),
    (
        CtcStreamingArtifactRole::OfficialSavedConfig,
        3_194,
        "6fc3dcc746bf20c1a1904fb2727333e35f98a504e173426e238e511981e17773",
    ),
];

/// Separate cached CTC ABI; never a legacy, RNNT, or full-context profile.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtcStreamingPackDescriptor {
    schema_version: u32,
    family: PackFamily,
    head: PackHead,
    styles: Vec<TranscriptStyle>,
    mode: PackMode,
    precision: ModelPrecision,
    provider: String,
    abi: String,
    future_context_ms: Vec<u16>,
    left_context_frames: usize,
    state_schema: String,
    provenance: PackProvenance,
    artifacts: BTreeMap<CtcStreamingArtifactRole, PackArtifact>,
    #[serde(default)]
    external_data: Vec<PackArtifact>,
}
impl CtcStreamingPackDescriptor {
    /// Parse and validate exact profile declarations.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "versioned pack manifest is too large"
        );
        let value: Self = toml::from_str(text).context("invalid v4 CTC streaming manifest")?;
        value.validate_profile()?;
        Ok(value)
    }
    fn validate_profile(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION
                && (self.family, self.head) == super::V4_CTC
                && self.mode == PackMode::Streaming
                && super::cpu_fp32(self.precision, &self.provider)
                && self.abi == "v4_ctc_streaming_split_v1"
                && valid_cache_context(
                    &self.future_context_ms,
                    self.left_context_frames,
                    &self.state_schema
                ),
            "unsupported v4 CTC streaming profile"
        );
        ensure!(
            both_styles(&self.styles),
            "v4 CTC streaming requires both styles"
        );
        ensure!(
            self.provenance
                .matches(MODEL_REPOSITORY, MODEL_REVISION, CHECKPOINT_SHA256),
            "unqualified v4 CTC streaming provenance"
        );
        ensure!(
            self.external_data.is_empty() && self.artifacts.len() == PINS.len(),
            "v4 CTC streaming requires exactly seven roles without external data"
        );
        self.validate_artifacts()
    }

    fn validate_artifacts(&self) -> Result<()> {
        let mut paths = BTreeSet::new();
        for (role, bytes, digest) in PINS {
            let a = self
                .artifacts
                .get(&role)
                .with_context(|| format!("missing {}", role.as_str()))?;
            ensure!(
                valid_basename(&a.file) && paths.insert(a.file.to_ascii_lowercase()),
                "invalid or duplicate v4 CTC streaming basename"
            );
            ensure!(
                a.bytes == bytes && a.sha256 == digest,
                "unqualified v4 CTC streaming artifact {}",
                role.as_str()
            );
        }
        Ok(())
    }
    /// Verify all pinned local bytes without inference or network.
    pub fn validate_in_dir(&self, dir: &Path) -> Result<QualifiedV4CtcStreamingPack> {
        self.validate_profile()?;
        let dir = dir
            .canonicalize()
            .context("v4 CTC streaming pack directory unavailable")?;
        ensure!(dir.is_dir(), "v4 CTC streaming pack path not a directory");
        for (role, _, _) in PINS {
            let a = &self.artifacts[&role];
            verify_artifact(&dir.join(&a.file), a)
                .with_context(|| format!("invalid v4 CTC streaming {}", role.as_str()))?;
        }
        Ok(QualifiedV4CtcStreamingPack {
            descriptor: self.clone(),
            dir,
            identity: self.content_identity(),
        })
    }
    fn content_identity(&self) -> String {
        pack_identity(
            b"gigastt/versioned-pack/schema-1/gigaam-v4/ctc/raw+e2e/streaming/fp32/cpu/v4-ctc-streaming-split-v1/160+320+640/left32/v4-zapformer-cache-v1",
            &self.provenance,
            self.artifacts.iter().map(|(role, artifact)| (role.as_str(), artifact)),
        )
    }
}

/// Immutable snapshot of the qualified local CTC streaming pack.
#[derive(Debug)]
pub struct QualifiedV4CtcStreamingPack {
    descriptor: CtcStreamingPackDescriptor,
    dir: PathBuf,
    identity: String,
}
impl QualifiedV4CtcStreamingPack {
    /// Strict local load, without executing a graph.
    pub fn load(dir: &Path) -> Result<Self> {
        CtcStreamingPackDescriptor::parse(&read_manifest_text(dir)?)?.validate_in_dir(dir)
    }
    /// Stable qualified bundle content identity.
    pub fn identity(&self) -> &str {
        &self.identity
    }
    fn read(&self, role: CtcStreamingArtifactRole) -> Result<Vec<u8>> {
        let a = self
            .descriptor
            .artifacts
            .get(&role)
            .context("missing CTC streaming role")?;
        read_artifact_bytes(&self.dir.join(&a.file), a)
    }
    /// Literal pinned character vocabulary, excluding the final blank.
    /// Tables are derived from the exact verified official saved configuration.
    pub fn vocabulary(&self, style: TranscriptStyle) -> Result<Vec<char>> {
        self.read(CtcStreamingArtifactRole::OfficialSavedConfig)?;
        let pieces = vocabulary(style);
        ensure!(
            pieces.len() + 1 == ctc_classes(style),
            "invalid pinned CTC streaming vocabulary size"
        );
        Ok(pieces)
    }
    #[cfg(v4_ort)]
    pub(crate) fn read_head(&self, style: TranscriptStyle) -> Result<VerifiedV4CtcStreamingGraph> {
        self.read_graph(match style {
            TranscriptStyle::Raw => CtcStreamingArtifactRole::RawCtc,
            TranscriptStyle::E2e => CtcStreamingArtifactRole::E2eCtc,
        })
    }

    #[cfg(v4_ort)]
    pub(crate) fn read_graph(
        &self,
        role: CtcStreamingArtifactRole,
    ) -> Result<VerifiedV4CtcStreamingGraph> {
        ensure!(
            role.graph_specs().is_some(),
            "CTC streaming metadata is not an ONNX graph"
        );
        Ok(VerifiedV4CtcStreamingGraph {
            role,
            bytes: self.read(role)?,
        })
    }
}
fn vocabulary(style: TranscriptStyle) -> Vec<char> {
    let v = match style {
        TranscriptStyle::Raw => " 'abcdefghijklmnopqrstuvwxyzабвгдежзийклмнопрстуфхцчшщъыьэюя",
        TranscriptStyle::E2e => {
            " !\"%&'+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz°ЁАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюяё—№"
        }
    };
    v.chars().collect()
}

#[cfg(v4_ort)]
pub(crate) struct VerifiedV4CtcStreamingGraph {
    role: CtcStreamingArtifactRole,
    bytes: Vec<u8>,
}
#[cfg(v4_ort)]
impl VerifiedV4CtcStreamingGraph {
    pub(crate) fn role(&self) -> CtcStreamingArtifactRole {
        self.role
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
mod tests;
