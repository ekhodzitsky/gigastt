//! Independent trust profile for the exact full-context Multilingual-v2 split export.

use super::*;
pub(super) mod external;
#[cfg(test)]
use external::parse_external_index;
#[cfg(any(test, v4_inference))]
use external::read_checked;
use external::{FilePin, checked_bytes, read_index, read_manifest, verify_file};

const MODEL_REPOSITORY: &str = "ai-sage/GigaAM-Multilingual-v2";
const MODEL_REVISION: &str = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8";
const CHECKPOINT_SHA256: &str = "1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869";
const INDEX_BYTES: u64 = 82_764;
const INDEX_SHA256: &str = "ce090f6ebd654dfe4108c6bf196b6bb80f3fc44994d217381119e1e9757566b6";
const EXTERNAL_COUNT: usize = 501;
const EXTERNAL_BYTES: u64 = 3_091_081_728;
const ABI: &str = "multilingual_v2_rnnt_split_v1";

const PINS: [ArtifactPin<'static>; 7] = [
    ArtifactPin {
        role: ArtifactRole::Encoder,
        bytes: 2_096_426,
        sha256: "395813a034ac3b8020d7766c8e98da282a13cb624bbfcf9c088be237bc78f6eb",
    },
    ArtifactPin {
        role: ArtifactRole::RawDecoder,
        bytes: 5_882_532,
        sha256: "bc2ccc1b0094370d5c60b1198e24b0753e72e69399b5d205fdda313a7719d3f3",
    },
    ArtifactPin {
        role: ArtifactRole::RawJoint,
        bytes: 4_327_188,
        sha256: "44469485f2d496aace02a2eb70a9984cfaa8487f3b57a9bc97c629835f30958b",
    },
    ArtifactPin {
        role: ArtifactRole::RawTokenizer,
        bytes: 26_877,
        sha256: "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423",
    },
    ArtifactPin {
        role: ArtifactRole::E2eDecoder,
        bytes: 8_442_532,
        sha256: "700cb6ba63077e27810a5f686c610063109684f24f72cba880beacac771a338d",
    },
    ArtifactPin {
        role: ArtifactRole::E2eJoint,
        bytes: 6_895_188,
        sha256: "da60fae34213c6da2c747c7baeef693747994c2b0c71bc575925261fbdc90085",
    },
    ArtifactPin {
        role: ArtifactRole::E2eTokenizer,
        bytes: 54_214,
        sha256: "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a",
    },
];

const ENCODER_INPUTS: &[TensorSpec] = &[
    tensor("audio_signal", F32, &[Batch, Fixed(64), MelFrames]),
    tensor("length", I64, &[Batch]),
    tensor("language_vector", F32, &[Batch, Fixed(32)]),
];
const ENCODER_OUTPUTS: &[TensorSpec] = &[
    tensor("encoded", F32, &[Batch, Fixed(1024), Frames]),
    tensor("encoded_len", I64, &[Batch]),
];
const JOINT_INPUTS: &[TensorSpec] = &[
    tensor("enc", F32, &[Batch, Fixed(1024), Frames]),
    tensor("dec", F32, &[Batch, Fixed(320), Fixed(1)]),
];
const COMMON: SplitAbi = SplitAbi {
    encoder_channels: 1024,
    max_symbols_per_step: 3,
    encoder_inputs: ENCODER_INPUTS,
    encoder_outputs: ENCODER_OUTPUTS,
    joint_inputs: JOINT_INPUTS,
    ..V4_RNNT_SPLIT_ABI
};
/// Semantic Multilingual-v2 tensor contract; raw and e2e have different blank
/// and class IDs even though they share a single acoustic encoder.
pub const fn multilingual_v2_abi(style: TranscriptStyle) -> &'static SplitAbi {
    const RAW: SplitAbi = SplitAbi {
        vocabulary_pieces: 2026,
        blank_id: 2026,
        joint_outputs: &[tensor(
            "joint",
            F32,
            &[Batch, Frames, Fixed(1), Fixed(2027)],
        )],
        ..COMMON
    };
    const E2E: SplitAbi = SplitAbi {
        vocabulary_pieces: 4026,
        blank_id: 4026,
        joint_outputs: &[tensor(
            "joint",
            F32,
            &[Batch, Frames, Fixed(1), Fixed(4027)],
        )],
        ..COMMON
    };
    match style {
        TranscriptStyle::Raw => &RAW,
        TranscriptStyle::E2e => &E2E,
    }
}

pub(super) fn qualified_provenance(source: &PackProvenance) -> bool {
    source.matches(MODEL_REPOSITORY, MODEL_REVISION, CHECKPOINT_SHA256)
}

/// Separately bounded explicit Multilingual-v2 manifest.
///
/// The manifest itself is at most 64 KiB. Its separately pinned external
/// index lists the exact 501 encoder initializer files and is not accepted by
/// the legacy or bilingual full-context manifest loaders.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct MultilingualV2PackDescriptor {
    /// Manifest schema number.
    pub schema_version: u32,
    /// Explicit model generation.
    pub family: PackFamily,
    /// RNNT head.
    pub head: PackHead,
    /// Raw and e2e head styles.
    pub styles: Vec<TranscriptStyle>,
    /// Full-context mode.
    pub mode: PackMode,
    /// FP32 model precision.
    pub precision: ModelPrecision,
    /// Explicit CPU provider.
    pub provider: String,
    /// Qualified split graph contract identifier.
    pub abi: String,
    /// Immutable exporter and published checkpoint origin.
    pub provenance: PackProvenance,
    /// Five graph and two tokenizer roles.
    pub artifacts: BTreeMap<ArtifactRole, PackArtifact>,
    /// Pinned auxiliary JSON inventory for the encoder's external data.
    pub encoder_external_index: PackArtifact,
}

impl MultilingualV2PackDescriptor {
    /// Parse and verify release declarations without opening large files.
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_with_names(text).map(|(descriptor, _)| descriptor)
    }

    fn parse_with_names(text: &str) -> Result<(Self, BTreeSet<String>)> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "Multilingual-v2 manifest is too large"
        );
        let descriptor: Self =
            toml::from_str(text).context("invalid Multilingual-v2 pack manifest")?;
        let names = descriptor.validate()?;
        Ok((descriptor, names))
    }

    fn validate(&self) -> Result<BTreeSet<String>> {
        ensure!(
            self.schema_version == SCHEMA_VERSION
                && self.family == PackFamily::GigaamMultilingualV2
                && self.head == PackHead::Rnnt
                && self.mode == PackMode::FullContext
                && self.precision == ModelPrecision::Fp32
                && self.provider == "cpu"
                && self.abi == ABI,
            "unsupported Multilingual-v2 pack profile; require explicit full-context RNNT FP32 CPU"
        );
        ensure!(
            both_styles(&self.styles),
            "Multilingual-v2 pack requires distinct raw and e2e styles"
        );
        ensure!(
            qualified_provenance(&self.provenance),
            "unqualified Multilingual-v2 source/checkpoint provenance"
        );
        self.validate_artifacts()
    }

    fn validate_artifacts(&self) -> Result<BTreeSet<String>> {
        ensure!(
            self.artifacts.len() == PINS.len(),
            "expected seven Multilingual-v2 artifact roles"
        );
        let mut names = BTreeSet::new();
        let index = &self.encoder_external_index;
        ensure!(
            index.bytes == INDEX_BYTES
                && index.sha256 == INDEX_SHA256
                && valid_basename(&index.file),
            "unqualified Multilingual-v2 external index"
        );
        names.insert(index.file.to_ascii_lowercase());
        for pin in PINS {
            let artifact = self
                .artifacts
                .get(&pin.role)
                .context("missing Multilingual-v2 artifact role")?;
            ensure!(
                artifact.bytes == pin.bytes && artifact.sha256 == pin.sha256,
                "unqualified Multilingual-v2 artifact {}",
                pin.role.as_str()
            );
            ensure!(
                valid_basename(&artifact.file) && names.insert(artifact.file.to_ascii_lowercase()),
                "unsafe or duplicate Multilingual-v2 artifact basename"
            );
        }
        Ok(names)
    }

    fn identity(&self) -> String {
        let mut hash = Sha256::new();
        hash_field(&mut hash, b"gigastt/versioned-pack/schema-1/gigaam-multilingual-v2/rnnt/raw+e2e/full-context/fp32/cpu/multilingual-v2-rnnt-split-v1");
        for (role, artifact) in &self.artifacts {
            hash_artifact(&mut hash, role.as_str(), artifact);
        }
        hash_field(&mut hash, INDEX_SHA256.as_bytes());
        hex_lower(&hash.finalize())
    }
}

/// A local Multilingual-v2 pack verified against the fixed release profile.
/// The engine re-verifies the actual bytes it consumes after this snapshot.
#[derive(Debug)]
pub struct QualifiedMultilingualV2Pack {
    dir: PathBuf,
    descriptor: MultilingualV2PackDescriptor,
    identity: String,
    // These pins were themselves authenticated against the fixed release hash.
    external: BTreeMap<String, FilePin>,
}

impl QualifiedMultilingualV2Pack {
    /// Hash the seven base files, auxiliary inventory and every external
    /// initializer. No runtime, MKL or ONNX session is opened.
    pub fn load(dir: &Path) -> Result<Self> {
        ensure!(
            std::fs::symlink_metadata(dir)
                .context("Multilingual-v2 file pack root is unavailable")?
                .is_dir(),
            "pack root must be a real directory"
        );
        let dir = dir
            .canonicalize()
            .context("Multilingual-v2 pack directory is unavailable")?;
        let manifest = read_manifest(&dir)?;
        let (descriptor, names) = MultilingualV2PackDescriptor::parse_with_names(&manifest)?;
        let external = read_index(
            &dir,
            &descriptor.encoder_external_index,
            names,
            (EXTERNAL_COUNT, EXTERNAL_BYTES),
        )?;
        for (role, artifact) in &descriptor.artifacts {
            verify_file(&dir.join(&artifact.file), artifact.bytes, &artifact.sha256)
                .with_context(|| format!("invalid Multilingual-v2 {} artifact", role.as_str()))?;
        }
        for (name, pin) in &external {
            verify_file(&dir.join(name), pin.bytes, &pin.sha256)
                .with_context(|| format!("invalid Multilingual-v2 external initializer {name}"))?;
        }
        let identity = descriptor.identity();
        Ok(Self {
            dir,
            descriptor,
            identity,
            external,
        })
    }

    /// Exact release declarations from the validated manifest.
    pub fn descriptor(&self) -> &MultilingualV2PackDescriptor {
        &self.descriptor
    }

    /// Stable byte identity, independent of local manifest ordering/basenames.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Number of individually verified external acoustic initializer files.
    pub fn external_initializer_count(&self) -> usize {
        self.external.len()
    }

    fn artifact_bytes(&self, role: ArtifactRole) -> Result<Vec<u8>> {
        let entry = self
            .descriptor
            .artifacts
            .get(&role)
            .context("missing verified Multilingual-v2 role")?;
        checked_bytes(&self.dir.join(&entry.file), entry.bytes, &entry.sha256)
    }

    pub(crate) fn read_tokenizer_bytes(&self, style: TranscriptStyle) -> Result<Vec<u8>> {
        self.artifact_bytes(match style {
            TranscriptStyle::Raw => ArtifactRole::RawTokenizer,
            TranscriptStyle::E2e => ArtifactRole::E2eTokenizer,
        })
    }

    #[cfg(v4_inference)]
    pub(crate) fn read_graph_bytes(
        &self,
        role: ArtifactRole,
    ) -> Result<VerifiedMultilingualV2Graph> {
        ensure!(
            !matches!(
                role,
                ArtifactRole::RawTokenizer | ArtifactRole::E2eTokenizer
            ),
            "tokenizer is not an ONNX graph"
        );
        let bytes = self.artifact_bytes(role)?;
        let mut external = Vec::new();
        if role == ArtifactRole::Encoder {
            external
                .try_reserve_exact(EXTERNAL_COUNT)
                .context("allocate initializer list")?;
            for (name, pin) in &self.external {
                let buffer = read_checked(&self.dir.join(name), pin)
                    .with_context(|| format!("invalid Multilingual-v2 initializer {name}"))?;
                external.push((name.clone(), std::sync::Arc::from(buffer)));
            }
        }
        Ok(VerifiedMultilingualV2Graph {
            role,
            bytes,
            external,
        })
    }
}

#[cfg(v4_inference)]
type ExternalInitializers = Vec<(String, std::sync::Arc<[u8]>)>;

#[cfg(v4_inference)]
pub(crate) struct VerifiedMultilingualV2Graph {
    role: ArtifactRole,
    bytes: Vec<u8>,
    external: ExternalInitializers,
}

#[cfg(v4_inference)]
impl VerifiedMultilingualV2Graph {
    pub(crate) fn into_parts(self) -> (ArtifactRole, Vec<u8>, ExternalInitializers) {
        (self.role, self.bytes, self.external)
    }
}

#[cfg(test)]
mod tests;
