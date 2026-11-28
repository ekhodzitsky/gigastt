//! Pinned official dynamic FP32 CTC streaming profile.
use super::{
    MAX_DESCRIPTOR_BYTES, MODEL_REPOSITORY, PackArtifact, PackFamily, PackHead, PackMode,
    PackProvenance, SCHEMA_VERSION, SOURCE_REPOSITORY, SOURCE_REVISION, StreamingArtifactRole,
    StreamingTensorSpec, TensorElement, TranscriptStyle, V4_STREAMING_CONTEXTS_MS,
    V4_STREAMING_LEFT_CONTEXT_FRAMES, ctc_classes, hash_field, read_artifact_bytes,
    read_manifest_text, valid_basename, verify_artifact,
};
use crate::{
    model::ModelPrecision,
    sha256::{Sha256, hex_lower},
};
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
                && self.family == PackFamily::GigaamV4
                && self.head == PackHead::Ctc
                && self.mode == PackMode::Streaming
                && self.precision == ModelPrecision::Fp32
                && self.provider == "cpu"
                && self.abi == "v4_ctc_streaming_split_v1"
                && self.future_context_ms == V4_STREAMING_CONTEXTS_MS
                && self.left_context_frames == V4_STREAMING_LEFT_CONTEXT_FRAMES
                && self.state_schema == "v4_zapformer_cache_v1",
            "unsupported v4 CTC streaming profile"
        );
        ensure!(
            self.styles.len() == 2
                && self.styles.contains(&TranscriptStyle::Raw)
                && self.styles.contains(&TranscriptStyle::E2e),
            "v4 CTC streaming requires both styles"
        );
        let p = &self.provenance;
        ensure!(
            p.source_repository == SOURCE_REPOSITORY
                && p.source_revision == SOURCE_REVISION
                && p.model_repository == MODEL_REPOSITORY
                && p.model_revision == "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b"
                && p.checkpoint_sha256
                    == "f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed"
                && p.license == "MIT",
            "unqualified v4 CTC streaming provenance"
        );
        ensure!(
            self.external_data.is_empty() && self.artifacts.len() == PINS.len(),
            "v4 CTC streaming requires exactly seven roles without external data"
        );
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
        let mut hash = Sha256::new();
        hash_field(&mut hash, b"gigastt/versioned-pack/schema-1/gigaam-v4/ctc/raw+e2e/streaming/fp32/cpu/v4-ctc-streaming-split-v1/160+320+640/left32/v4-zapformer-cache-v1");
        let p = &self.provenance;
        for value in [
            &p.source_repository,
            &p.source_revision,
            &p.model_repository,
            &p.model_revision,
            &p.checkpoint_sha256,
            &p.license,
        ] {
            hash_field(&mut hash, value.as_bytes());
        }
        for (role, a) in &self.artifacts {
            hash_field(&mut hash, role.as_str().as_bytes());
            hash_field(&mut hash, &a.bytes.to_le_bytes());
            hash_field(&mut hash, a.sha256.as_bytes());
        }
        hex_lower(&hash.finalize())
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
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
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

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub(crate) struct VerifiedV4CtcStreamingGraph {
    role: CtcStreamingArtifactRole,
    bytes: Vec<u8>,
}
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
impl VerifiedV4CtcStreamingGraph {
    pub(crate) fn role(&self) -> CtcStreamingArtifactRole {
        self.role
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor() -> String {
        let mut text = format!(
            "schema_version=1\nfamily=\"gigaam_v4\"\nhead=\"ctc\"\nstyles=[\"raw\",\"e2e\"]\nmode=\"streaming\"\nprecision=\"fp32\"\nprovider=\"cpu\"\nabi=\"v4_ctc_streaming_split_v1\"\nfuture_context_ms=[160,320,640]\nleft_context_frames=32\nstate_schema=\"v4_zapformer_cache_v1\"\n[provenance]\nsource_repository=\"{SOURCE_REPOSITORY}\"\nsource_revision=\"{SOURCE_REVISION}\"\nmodel_repository=\"{MODEL_REPOSITORY}\"\nmodel_revision=\"5b81216afa29c8b5a1a3e64c424c8416e18c1e5b\"\ncheckpoint_sha256=\"f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed\"\nlicense=\"MIT\"\n"
        );
        for (role, size, hash) in PINS {
            let role = role.as_str();
            text.push_str(&format!(
                "[artifacts.{role}]\nfile=\"{role}.bin\"\nbytes={size}\nsha256=\"{hash}\"\n"
            ));
        }
        text
    }
    #[test]
    fn test_v4_ctc_streaming_descriptor_rejects_wrong_profile_and_role_pins() {
        let text = descriptor();
        let d = CtcStreamingPackDescriptor::parse(&text).unwrap();
        assert_eq!(d.content_identity().len(), 64);
        for (old, new) in [
            ("head=\"ctc\"", "head=\"rnnt\""),
            ("mode=\"streaming\"", "mode=\"full_context\""),
            ("provider=\"cpu\"", "provider=\"cuda\""),
            ("160,320,640", "160,240,640"),
            ("raw_ctc.bin", "../raw_ctc.bin"),
            ("raw_ctc.bin", "e2e_ctc.bin"),
            (PINS[2].2, PINS[3].2),
        ] {
            assert!(
                CtcStreamingPackDescriptor::parse(&text.replace(old, new)).is_err(),
                "accepted {new}"
            );
        }
        let temp = tempfile::tempdir().unwrap();
        assert!(d.validate_in_dir(temp.path()).is_err());
    }

    #[test]
    fn test_v4_ctc_streaming_vocabulary_geometry() {
        for style in [TranscriptStyle::Raw, TranscriptStyle::E2e] {
            let chars = vocabulary(style);
            assert_eq!(chars.len() + 1, ctc_classes(style));
            assert_eq!(chars[0], ' ');
            assert_eq!(
                chars.iter().copied().collect::<BTreeSet<_>>().len(),
                chars.len()
            );
        }
    }

    #[test]
    #[ignore = "requires exact local independently qualified CTC packs"]
    fn test_v4_ctc_streaming_pack_exact_and_file_vocabulary() {
        let stream = PathBuf::from(std::env::var("GIGASTT_V4_CTC_STREAMING_PACK").unwrap());
        let file = PathBuf::from(std::env::var("GIGASTT_V4_CTC_PACK").unwrap());
        let stream = QualifiedV4CtcStreamingPack::load(&stream).unwrap();
        let file = super::super::QualifiedV4CtcPack::load(&file).unwrap();
        assert_ne!(stream.identity(), file.identity());
        for style in [TranscriptStyle::Raw, TranscriptStyle::E2e] {
            assert_eq!(
                stream.vocabulary(style).unwrap(),
                file.vocabulary(style).unwrap()
            );
        }
    }
}
