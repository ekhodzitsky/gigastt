//! Explicit, content-pinned full-context v4 CTC FP32 profile.

use super::{
    MAX_DESCRIPTOR_BYTES, MODEL_REPOSITORY, PackArtifact, PackFamily, PackHead, PackMode,
    PackProvenance, SCHEMA_VERSION, SOURCE_REPOSITORY, SOURCE_REVISION, TranscriptStyle,
    hash_field, read_artifact_bytes, read_manifest_text, valid_basename, valid_digest,
    verify_artifact,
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

const MODEL_REVISION: &str = "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b";
const CHECKPOINT_SHA256: &str = "f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed";

/// ABI for the split encoder and actual CTC log-probability heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum CtcPackAbi {
    /// Explicit full-context, batch-one CPU FP32 CTC.
    #[serde(rename = "v4_ctc_split_v1")]
    V4CtcSplitV1,
}

/// Artifact identities are independent of filenames or selected output style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CtcArtifactRole {
    /// Shared log-mel encoder.
    Encoder,
    /// Raw CTC head, returning 61 log probabilities per frame.
    RawCtc,
    /// Formatted CTC head, returning 146 log probabilities per frame.
    E2eCtc,
    /// Exact author checkpoint configuration with both literal vocabularies.
    Config,
}

impl CtcArtifactRole {
    /// Stable role spelling in the pack descriptor.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::RawCtc => "raw_ctc",
            Self::E2eCtc => "e2e_ctc",
            Self::Config => "config",
        }
    }
}

const PINS: [(CtcArtifactRole, u64, &str); 4] = [
    (
        CtcArtifactRole::Encoder,
        951_218_059,
        "7e57b039b134cd1cbc8570086353cf1b9b2bdd921d557fa647ad437c689dc04a",
    ),
    (
        CtcArtifactRole::RawCtc,
        188_265,
        "ab41d2d5188ca24fe15d69533306f74bd725bd318e3a90ba978d83a3936be10f",
    ),
    (
        CtcArtifactRole::E2eCtc,
        449_728,
        "e678c6373d389176a908c625c0ceaa97b5ff95091e671b5e69a8cc589972d1be",
    ),
    (
        CtcArtifactRole::Config,
        5_517,
        "e4fb0cf68ebe043cd456409352c311c8e946d3fc3a8dd3d7239925ba36020588",
    ),
];

/// Number of CTC classes, including the final blank, for this exact profile.
pub const fn ctc_classes(style: TranscriptStyle) -> usize {
    match style {
        TranscriptStyle::Raw => 61,
        TranscriptStyle::E2e => 146,
    }
}

/// Descriptor for only the v4 full-context CTC pack, never legacy or RNNT.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtcPackDescriptor {
    schema_version: u32,
    family: PackFamily,
    head: PackHead,
    styles: Vec<TranscriptStyle>,
    mode: PackMode,
    precision: ModelPrecision,
    provider: String,
    abi: CtcPackAbi,
    provenance: PackProvenance,
    artifacts: BTreeMap<CtcArtifactRole, PackArtifact>,
    #[serde(default)]
    external_data: Vec<PackArtifact>,
}

impl CtcPackDescriptor {
    /// Parse profile declarations without accessing local artifact bytes.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "versioned pack manifest is too large"
        );
        let this: Self = toml::from_str(text).context("invalid v4 CTC model pack manifest")?;
        this.validate_profile()?;
        Ok(this)
    }

    fn validate_profile(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION
                && self.family == PackFamily::GigaamV4
                && self.head == PackHead::Ctc
                && self.abi == CtcPackAbi::V4CtcSplitV1
                && self.mode == PackMode::FullContext
                && self.precision == ModelPrecision::Fp32
                && self.provider == "cpu",
            "unsupported v4 CTC pack profile; require CPU FP32 full context",
        );
        ensure!(
            self.styles.len() == 2
                && self.styles.contains(&TranscriptStyle::Raw)
                && self.styles.contains(&TranscriptStyle::E2e),
            "v4 CTC pack requires distinct raw and e2e styles"
        );
        let p = &self.provenance;
        ensure!(
            p.source_repository == SOURCE_REPOSITORY
                && p.source_revision == SOURCE_REVISION
                && p.model_repository == MODEL_REPOSITORY
                && p.model_revision == MODEL_REVISION
                && p.checkpoint_sha256 == CHECKPOINT_SHA256
                && p.license == "MIT",
            "unqualified v4 CTC source/checkpoint provenance"
        );
        ensure!(
            self.external_data.is_empty(),
            "external ONNX data is not qualified for v4 CTC"
        );
        ensure!(
            self.artifacts.len() == PINS.len(),
            "v4 CTC pack must declare exactly four roles"
        );
        let mut filenames = BTreeSet::new();
        for (role, _, _) in PINS {
            let a = self
                .artifacts
                .get(&role)
                .with_context(|| format!("missing {}", role.as_str()))?;
            ensure!(
                valid_basename(&a.file) && filenames.insert(a.file.to_ascii_lowercase()),
                "invalid or duplicate v4 CTC artifact basename: {}",
                role.as_str()
            );
            ensure!(
                a.bytes > 0 && valid_digest(&a.sha256),
                "invalid v4 CTC artifact size or SHA-256: {}",
                role.as_str()
            );
        }
        Ok(())
    }

    /// Verify both styles and the shared encoder against the qualified digests.
    /// No session, network access, old pack fallback or unpinned external data.
    pub fn validate_in_dir(&self, dir: &Path) -> Result<QualifiedV4CtcPack> {
        self.validate_profile()?;
        for (role, size, hash) in PINS {
            let a = &self.artifacts[&role];
            ensure!(
                a.bytes == size && a.sha256 == hash,
                "v4 CTC {} is not qualified",
                role.as_str()
            );
        }
        let dir = dir
            .canonicalize()
            .context("v4 CTC pack directory is unavailable")?;
        ensure!(dir.is_dir(), "v4 CTC pack path is not a directory");
        for (role, _, _) in PINS {
            let a = &self.artifacts[&role];
            verify_artifact(&dir.join(&a.file), a)
                .with_context(|| format!("invalid v4 CTC {} artifact", role.as_str()))?;
        }
        Ok(QualifiedV4CtcPack {
            descriptor: self.clone(),
            dir,
            identity: self.content_identity(),
        })
    }

    fn content_identity(&self) -> String {
        let mut hash = Sha256::new();
        hash_field(&mut hash, b"gigastt/versioned-pack/schema-1/gigaam-v4/ctc/raw+e2e/full-context/fp32/cpu/v4-ctc-split-v1");
        let p = &self.provenance;
        for f in [
            &p.source_repository,
            &p.source_revision,
            &p.model_repository,
            &p.model_revision,
            &p.checkpoint_sha256,
            &p.license,
        ] {
            hash_field(&mut hash, f.as_bytes());
        }
        for (role, a) in &self.artifacts {
            hash_field(&mut hash, role.as_str().as_bytes());
            hash_field(&mut hash, &a.bytes.to_le_bytes());
            hash_field(&mut hash, a.sha256.as_bytes());
        }
        hex_lower(&hash.finalize())
    }
}

/// A snapshot of verified local full-context CTC assets.
#[derive(Debug)]
pub struct QualifiedV4CtcPack {
    descriptor: CtcPackDescriptor,
    dir: PathBuf,
    identity: String,
}

impl QualifiedV4CtcPack {
    /// Verify the exact local pack, without executing a graph or downloading.
    pub fn load(dir: &Path) -> Result<Self> {
        CtcPackDescriptor::parse(&read_manifest_text(dir)?)?.validate_in_dir(dir)
    }

    /// Stable content identity, independent of local basenames.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Reverify and parse the official character vocabulary. ID zero is a
    /// literal space; the blank is a separate final ID, not in this slice.
    pub fn vocabulary(&self, style: TranscriptStyle) -> Result<Vec<char>> {
        let bytes = self.read(CtcArtifactRole::Config)?;
        let doc: AuthorConfig =
            serde_json::from_slice(&bytes).context("invalid official v4 CTC config")?;
        let d = doc.cfg.decodings;
        let v = match style {
            TranscriptStyle::Raw => d.raw,
            TranscriptStyle::E2e => d.e2e,
        };
        parse_vocabulary(&v.vocabulary, ctc_classes(style))
    }

    fn read(&self, role: CtcArtifactRole) -> Result<Vec<u8>> {
        let a = self
            .descriptor
            .artifacts
            .get(&role)
            .context("missing verified CTC role")?;
        read_artifact_bytes(&self.dir.join(&a.file), a)
    }

    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    pub(crate) fn read_graph(&self, role: CtcArtifactRole) -> Result<VerifiedV4CtcGraph> {
        ensure!(
            role != CtcArtifactRole::Config,
            "CTC config is not an ONNX graph"
        );
        Ok(VerifiedV4CtcGraph {
            role,
            bytes: self.read(role)?,
        })
    }
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub(crate) struct VerifiedV4CtcGraph {
    role: CtcArtifactRole,
    bytes: Vec<u8>,
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
impl VerifiedV4CtcGraph {
    pub(crate) fn role(&self) -> CtcArtifactRole {
        self.role
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[derive(Deserialize)]
struct AuthorConfig {
    cfg: AuthorModel,
}
#[derive(Deserialize)]
struct AuthorModel {
    decodings: AuthorDecodings,
}
#[derive(Deserialize)]
struct AuthorDecodings {
    raw: AuthorVocabulary,
    e2e: AuthorVocabulary,
}
#[derive(Deserialize)]
struct AuthorVocabulary {
    vocabulary: Vec<String>,
}

fn parse_vocabulary(entries: &[String], classes: usize) -> Result<Vec<char>> {
    ensure!(
        entries.len() + 1 == classes,
        "unexpected v4 CTC vocabulary length"
    );
    let mut unique = BTreeSet::new();
    entries
        .iter()
        .enumerate()
        .map(|(id, item)| {
            let mut chars = item.chars();
            let ch = chars.next().context("empty v4 CTC vocabulary entry")?;
            ensure!(
                chars.next().is_none()
                    && unique.insert(ch)
                    && if id == 0 {
                        ch == ' '
                    } else {
                        !ch.is_whitespace()
                    },
                "invalid literal character at v4 CTC vocabulary ID {id}"
            );
            Ok(ch)
        })
        .collect()
}

#[cfg(test)]
mod tests;
