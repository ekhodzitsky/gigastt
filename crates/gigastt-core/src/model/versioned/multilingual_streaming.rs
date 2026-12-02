//! Independently pinned, language-conditioned Multilingual-v2 streaming pack.

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
use super::multilingual::read_checked;
use super::multilingual::{
    FilePin, checked_bytes, open_regular, parse_external_index, verify_file,
};
use super::*;
use crate::model::{
    StreamingArtifactRole as Role, StreamingTensorSpec, V4_STREAMING_CONTEXTS_MS,
    V4_STREAMING_LEFT_CONTEXT_FRAMES,
};

#[path = "multilingual_streaming_abi.rs"]
mod abi;
pub use abi::{
    MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES, MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
};

const MODEL: &str = "ai-sage/GigaAM-Multilingual-v2";
const REVISION: &str = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8";
const CHECKPOINT: &str = "1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869";
const ABI: &str = "multilingual_v2_rnnt_streaming_split_v1";
const STATE: &str = "multilingual_v2_zapformer_cache_v1";
const INDEX_BYTES: u64 = 92_685;
const INDEX_SHA256: &str = "ffe9d78fa59c6334719e7581ed6bf4bee2d0c567b3ab72ef23a48723c6a75a3c";
const EXTERNAL_COUNT: usize = 532;
const EXTERNAL_BYTES: u64 = 3_082_549_248;
const PINS: [(Role, u64, &str); 11] = [
    (
        Role::Frontend,
        8688958,
        "c4e85b42315dce85fd0edb2284783d2842e6ba6dc510cabd5b8b167399e108bd",
    ),
    (
        Role::Step,
        2296100,
        "61659d4f82750d4e13b53c1cda31d823356b13df6eca43e5124300dfc8497853",
    ),
    (
        Role::RawDecoder,
        5882532,
        "bc2ccc1b0094370d5c60b1198e24b0753e72e69399b5d205fdda313a7719d3f3",
    ),
    (
        Role::RawJoint,
        4327188,
        "44469485f2d496aace02a2eb70a9984cfaa8487f3b57a9bc97c629835f30958b",
    ),
    (
        Role::RawTokenizer,
        26877,
        "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423",
    ),
    (
        Role::E2eDecoder,
        8442532,
        "700cb6ba63077e27810a5f686c610063109684f24f72cba880beacac771a338d",
    ),
    (
        Role::E2eJoint,
        6895188,
        "da60fae34213c6da2c747c7baeef693747994c2b0c71bc575925261fbdc90085",
    ),
    (
        Role::E2eTokenizer,
        54214,
        "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a",
    ),
    (
        Role::OfficialStateManifest,
        11010,
        "36609551a7f4fcc64340b3aa0d7cb3436e123fd82f0cfdc09716a3a2ded61c91",
    ),
    (
        Role::OfficialManifestAlias,
        11010,
        "36609551a7f4fcc64340b3aa0d7cb3436e123fd82f0cfdc09716a3a2ded61c91",
    ),
    (
        Role::OfficialSavedConfig,
        2262,
        "9f98d5e72d42bb442b23235ed21108f7214218c1a2cfe4be1ab0fb574cc9f4c7",
    ),
];
/// Trusted metadata for this conditioned ABI only; not the v4 unconditioned role spec.
pub const fn multilingual_streaming_graph_specs(
    role: Role,
) -> Option<(
    &'static [StreamingTensorSpec],
    &'static [StreamingTensorSpec],
)> {
    match role {
        Role::Frontend => Some((abi::FRONTEND_INPUTS, abi::FRONTEND_OUTPUTS)),
        Role::Step => Some((abi::STEP_INPUTS, abi::STEP_OUTPUTS)),
        Role::RawDecoder | Role::E2eDecoder => Some((abi::DECODER_INPUTS, abi::DECODER_OUTPUTS)),
        Role::RawJoint => Some((abi::RAW_JOINT_INPUTS, abi::RAW_JOINT_OUTPUTS)),
        Role::E2eJoint => Some((abi::E2E_JOINT_INPUTS, abi::E2E_JOINT_OUTPUTS)),
        _ => None,
    }
}

/// Separate bounded Multilingual-v2 streaming manifest with one authenticated
/// auxiliary external-data inventory. Ordinary v4 and full-context loaders
/// are not widened to admit this ABI.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct MultilingualStreamingPackDescriptor {
    /// Manifest schema number.
    pub schema_version: u32,
    /// Explicit Multilingual-v2 family.
    pub family: PackFamily,
    /// RNNT head.
    pub head: PackHead,
    /// Distinct raw and e2e heads.
    pub styles: Vec<TranscriptStyle>,
    /// Streaming only.
    pub mode: PackMode,
    /// FP32 only.
    pub precision: ModelPrecision,
    /// CPU only.
    pub provider: String,
    /// Conditioned split streaming ABI identifier.
    pub abi: String,
    /// Three qualified future contexts in milliseconds.
    pub future_context_ms: Vec<u16>,
    /// Exact 32-frame left history.
    pub left_context_frames: usize,
    /// Trusted 4+100 cache schema, not caller-declared shapes.
    pub state_schema: String,
    /// Pinned official checkpoint and exporter origin.
    pub provenance: PackProvenance,
    /// Exact separate roles, including official metadata.
    pub artifacts: BTreeMap<Role, PackArtifact>,
    /// Authenticated regular auxiliary index for the step's external weights.
    pub encoder_external_index: PackArtifact,
}
impl MultilingualStreamingPackDescriptor {
    /// Parse a bounded manifest without loading model bytes.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "Multilingual streaming manifest is too large"
        );
        let value: Self =
            toml::from_str(text).context("invalid Multilingual-v2 streaming manifest")?;
        value.validate()?;
        Ok(value)
    }
    fn validate(&self) -> Result<BTreeSet<String>> {
        ensure!(
            self.schema_version == SCHEMA_VERSION
                && self.family == PackFamily::GigaamMultilingualV2
                && self.head == PackHead::Rnnt
                && self.mode == PackMode::Streaming
                && self.precision == ModelPrecision::Fp32
                && self.provider == "cpu"
                && self.abi == ABI
                && self.state_schema == STATE,
            "unsupported Multilingual-v2 streaming profile"
        );
        ensure!(
            self.styles.len() == 2
                && self.styles.contains(&TranscriptStyle::Raw)
                && self.styles.contains(&TranscriptStyle::E2e),
            "both Multilingual streaming styles are required"
        );
        ensure!(
            self.future_context_ms == V4_STREAMING_CONTEXTS_MS
                && self.left_context_frames == V4_STREAMING_LEFT_CONTEXT_FRAMES,
            "unqualified Multilingual streaming context"
        );
        let p = &self.provenance;
        ensure!(
            p.source_repository == SOURCE_REPOSITORY
                && p.source_revision == SOURCE_REVISION
                && p.model_repository == MODEL
                && p.model_revision == REVISION
                && p.checkpoint_sha256 == CHECKPOINT
                && p.license == "MIT",
            "unqualified Multilingual streaming provenance"
        );
        ensure!(
            self.artifacts.len() == PINS.len(),
            "eleven Multilingual streaming artifacts required"
        );
        let i = &self.encoder_external_index;
        ensure!(
            i.bytes == INDEX_BYTES && i.sha256 == INDEX_SHA256 && valid_basename(&i.file),
            "unqualified Multilingual streaming external index"
        );
        let mut names = BTreeSet::from([i.file.to_ascii_lowercase()]);
        for (role, size, hash) in PINS {
            let a = self
                .artifacts
                .get(&role)
                .context("missing Multilingual streaming role")?;
            ensure!(
                a.bytes == size && a.sha256 == hash,
                "unqualified {} Multilingual streaming role",
                role.as_str()
            );
            ensure!(
                valid_basename(&a.file) && names.insert(a.file.to_ascii_lowercase()),
                "unsafe or duplicate Multilingual streaming role basename"
            );
        }
        Ok(names)
    }
    fn identity(&self) -> String {
        let mut hash = Sha256::new();
        hash_field(&mut hash,b"gigastt/versioned-pack/schema-1/gigaam-multilingual-v2/rnnt/raw+e2e/streaming/fp32/cpu/conditioned-windowed-v1/160+320+640/left32/zapformer-4+100-v1");
        for field in [
            &self.provenance.source_repository,
            &self.provenance.source_revision,
            &self.provenance.model_repository,
            &self.provenance.model_revision,
            &self.provenance.checkpoint_sha256,
            &self.provenance.license,
        ] {
            hash_field(&mut hash, field.as_bytes());
        }
        for (role, a) in &self.artifacts {
            hash_field(&mut hash, role.as_str().as_bytes());
            hash_field(&mut hash, &a.bytes.to_le_bytes());
            hash_field(&mut hash, a.sha256.as_bytes());
        }
        hash_field(&mut hash, &INDEX_BYTES.to_le_bytes());
        hash_field(&mut hash, INDEX_SHA256.as_bytes());
        hex_lower(&hash.finalize())
    }
}

/// Validated local graph group, independent of a file pack or live session.
#[derive(Debug)]
pub struct QualifiedMultilingualStreamingPack {
    dir: PathBuf,
    descriptor: MultilingualStreamingPackDescriptor,
    identity: String,
    external: BTreeMap<String, FilePin>,
}
impl QualifiedMultilingualStreamingPack {
    /// Verify every role and all exact external files without creating a session.
    pub fn load(dir: &Path) -> Result<Self> {
        ensure!(
            std::fs::symlink_metadata(dir)
                .context("Multilingual-v2 native streaming pack root is unavailable")?
                .is_dir(),
            "pack root must be a real directory"
        );
        let dir = dir.canonicalize()?;
        let mut manifest = String::new();
        open_regular(&dir.join(MANIFEST_FILE), MAX_DESCRIPTOR_BYTES)?
            .take(MAX_DESCRIPTOR_BYTES + 1)
            .read_to_string(&mut manifest)?;
        let descriptor = MultilingualStreamingPackDescriptor::parse(&manifest)?;
        let names = descriptor.validate()?;
        let index = &descriptor.encoder_external_index;
        let bytes = checked_bytes(&dir.join(&index.file), INDEX_BYTES, INDEX_SHA256)?;
        let external = parse_external_index(&bytes, EXTERNAL_COUNT, EXTERNAL_BYTES, names)?;
        for (role, a) in &descriptor.artifacts {
            verify_file(&dir.join(&a.file), a.bytes, &a.sha256).with_context(|| {
                format!("invalid {} Multilingual streaming role", role.as_str())
            })?;
        }
        for (name, pin) in &external {
            verify_file(&dir.join(name), pin.bytes, &pin.sha256)
                .with_context(|| format!("invalid Multilingual streaming initializer {name}"))?;
        }
        let identity = descriptor.identity();
        Ok(Self {
            dir,
            descriptor,
            identity,
            external,
        })
    }
    /// Canonical directory containing the verified pack.
    pub fn directory(&self) -> &Path {
        &self.dir
    }
    /// Exact validated descriptor.
    pub fn descriptor(&self) -> &MultilingualStreamingPackDescriptor {
        &self.descriptor
    }
    /// Family/mode-specific byte identity (no path dependency).
    pub fn identity(&self) -> &str {
        &self.identity
    }
    /// Number of independently verified external initializer files.
    pub fn external_initializer_count(&self) -> usize {
        self.external.len()
    }
    fn artifact_bytes(&self, role: Role) -> Result<Vec<u8>> {
        let a = self
            .descriptor
            .artifacts
            .get(&role)
            .context("missing verified Multilingual streaming role")?;
        checked_bytes(&self.dir.join(&a.file), a.bytes, &a.sha256)
    }
    pub(crate) fn read_tokenizer_bytes(&self, style: TranscriptStyle) -> Result<Vec<u8>> {
        self.artifact_bytes(match style {
            TranscriptStyle::Raw => Role::RawTokenizer,
            TranscriptStyle::E2e => Role::E2eTokenizer,
        })
    }
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    pub(crate) fn read_graph_bytes(
        &self,
        role: Role,
    ) -> Result<VerifiedMultilingualStreamingGraph> {
        ensure!(
            multilingual_streaming_graph_specs(role).is_some(),
            "not a verified Multilingual streaming ONNX graph"
        );
        let bytes = self.artifact_bytes(role)?;
        let mut external = Vec::new();
        if role == Role::Step {
            external.try_reserve_exact(EXTERNAL_COUNT)?;
            for (name, pin) in &self.external {
                let buffer = read_checked(&self.dir.join(name), pin)?;
                external.push((name.clone(), std::sync::Arc::from(buffer)));
            }
        }
        Ok(VerifiedMultilingualStreamingGraph {
            role,
            bytes,
            external,
        })
    }
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
type ExternalBuffers = Vec<(String, std::sync::Arc<[u8]>)>;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub(crate) struct VerifiedMultilingualStreamingGraph {
    role: Role,
    bytes: Vec<u8>,
    external: ExternalBuffers,
}
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
impl VerifiedMultilingualStreamingGraph {
    pub(crate) fn into_parts(self) -> (Role, Vec<u8>, ExternalBuffers) {
        (self.role, self.bytes, self.external)
    }
}

#[cfg(test)]
#[path = "multilingual_streaming_tests.rs"]
mod tests;
