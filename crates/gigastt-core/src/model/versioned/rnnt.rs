//! Qualification and head selection for the full-context v4 RNN-T pack.
use super::*;

impl ArtifactRole {
    /// Stable role name used in manifests and content identities.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::RawDecoder => "raw_decoder",
            Self::RawJoint => "raw_joint",
            Self::RawTokenizer => "raw_tokenizer",
            Self::E2eDecoder => "e2e_decoder",
            Self::E2eJoint => "e2e_joint",
            Self::E2eTokenizer => "e2e_tokenizer",
        }
    }
}

const REQUIRED_ROLES: [ArtifactRole; 7] = [
    ArtifactRole::Encoder,
    ArtifactRole::RawDecoder,
    ArtifactRole::RawJoint,
    ArtifactRole::RawTokenizer,
    ArtifactRole::E2eDecoder,
    ArtifactRole::E2eJoint,
    ArtifactRole::E2eTokenizer,
];

// Exact locally qualified FP32 exports from the pinned official HF checkpoint.
// Their actual ONNX ABI and token/frame/confidence parity were validated before
// admission. A different export requires a separately qualified profile, even
// if it declares the same tensor shapes and an internally consistent digest.
pub(super) const V4_SPLIT_PINS: [ArtifactPin<'static>; 7] = [
    ArtifactPin {
        role: ArtifactRole::Encoder,
        bytes: 951_218_063,
        sha256: "62fd1735d1a3cf45d83d525c1857fd5df807be9c5d38cd61a5af52f9de2888b6",
    },
    ArtifactPin {
        role: ArtifactRole::RawDecoder,
        bytes: 4_599_970,
        sha256: "2881cef81aa7f1e559293306bdbc2059be209065f6ce4ac45140b1c818cc8879",
    },
    ArtifactPin {
        role: ArtifactRole::RawJoint,
        bytes: 2_712_938,
        sha256: "38815775659e398cf9b0d977b92707557f2dcaea73c482233b7d5c6fb86fe95f",
    },
    ArtifactPin {
        role: ArtifactRole::RawTokenizer,
        bytes: 15_374,
        sha256: "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
    },
    ArtifactPin {
        role: ArtifactRole::E2eDecoder,
        bytes: 4_599_970,
        sha256: "087ea392f825547ecc707e37f091d31ab211ec3ca2ee23dd86298d07621d4545",
    },
    ArtifactPin {
        role: ArtifactRole::E2eJoint,
        bytes: 2_712_938,
        sha256: "4964b0a350f35c78da1d100705b83fe05dfdf95e8535b970192985385f366ed7",
    },
    ArtifactPin {
        role: ArtifactRole::E2eTokenizer,
        bytes: 14_686,
        sha256: "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
    },
];

impl VersionedPackDescriptor {
    /// Parse a versioned descriptor without accessing artifact files.
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(
            text.len() as u64 <= MAX_DESCRIPTOR_BYTES,
            "versioned pack manifest is too large"
        );
        let descriptor: Self =
            toml::from_str(text).context("invalid versioned model pack manifest")?;
        descriptor.validate_profile()?;
        Ok(descriptor)
    }

    /// Load a regular, bounded `manifest.toml`. A missing manifest is an error
    /// here, not permission to fall back to a legacy model directory.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::parse(&read_manifest_text(dir)?)
    }

    fn validate_profile(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION,
            "unsupported model pack schema version"
        );
        ensure!(
            self.family == PackFamily::GigaamV4
                && self.head == PackHead::Rnnt
                && self.abi == PackAbi::V4RnntSplitV1,
            "unsupported model pack family/head/ABI"
        );
        ensure!(
            self.mode == PackMode::FullContext
                && self.precision == ModelPrecision::Fp32
                && self.provider == "cpu",
            "only the explicit CPU FP32 full-context v4 split profile is qualified"
        );
        ensure!(
            both_styles(&self.styles),
            "versioned v4 pack requires both distinct raw and e2e styles"
        );
        ensure!(
            self.provenance
                .matches(MODEL_REPOSITORY, MODEL_REVISION, CHECKPOINT_SHA256),
            "unqualified v4 source/checkpoint provenance"
        );
        ensure!(
            self.external_data.is_empty(),
            "external ONNX data is not qualified by this profile"
        );
        ensure!(
            self.artifacts.len() == REQUIRED_ROLES.len(),
            "versioned v4 pack must declare exactly seven artifact roles"
        );
        self.validate_artifacts()
    }

    fn validate_artifacts(&self) -> Result<()> {
        let mut filenames = BTreeSet::new();
        for role in REQUIRED_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .with_context(|| format!("missing artifact role {}", role.as_str()))?;
            ensure!(
                valid_basename(&artifact.file),
                "artifact {} must use a safe basename",
                role.as_str()
            );
            ensure!(
                filenames.insert(artifact.file.to_ascii_lowercase()),
                "duplicate artifact basename"
            );
            ensure!(
                artifact.bytes > 0 && valid_digest(&artifact.sha256),
                "invalid size or SHA-256 for artifact {}",
                role.as_str()
            );
        }
        Ok(())
    }

    /// Verify both heads and all other declared files against the exact known
    /// release profile, then hash each local regular file. No network, graph
    /// loading, implicit selection, or fallback is performed.
    pub fn validate_in_dir(&self, dir: &Path) -> Result<QualifiedV4Pack> {
        self.validate_with_pins(dir, &V4_SPLIT_PINS)
    }

    // Kept private: tests can exercise byte verification with tiny fixtures,
    // but public callers cannot supply trust roots or bypass role-specific pins.
    pub(super) fn validate_with_pins(
        &self,
        dir: &Path,
        pins: &[ArtifactPin<'_>],
    ) -> Result<QualifiedV4Pack> {
        self.validate_profile()?;
        let dir = dir
            .canonicalize()
            .context("model pack directory is unavailable")?;
        ensure!(dir.is_dir(), "model pack path is not a directory");
        // Reject all mismatched declarations before reading large graphs.
        for role in REQUIRED_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .context("missing required artifact")?;
            let pin = pins
                .iter()
                .find(|p| p.role == role)
                .context("missing qualified artifact pin")?;
            ensure!(
                artifact.bytes == pin.bytes && artifact.sha256 == pin.sha256,
                "artifact {} is not qualified by the v4 split profile",
                role.as_str()
            );
        }
        for role in REQUIRED_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .context("missing required artifact")?;
            verify_artifact(&dir.join(&artifact.file), artifact)
                .with_context(|| format!("invalid {} artifact", role.as_str()))?;
        }
        Ok(QualifiedV4Pack {
            descriptor: self.clone(),
            dir,
            identity: self.content_identity(),
        })
    }

    pub(super) fn content_identity(&self) -> String {
        pack_identity(
           b"gigastt/versioned-pack/schema-1/gigaam-v4/rnnt/raw+e2e/full-context/fp32/cpu/v4-rnnt-split-v1",
           &self.provenance,
           self.artifacts.iter().map(|(role,artifact)| (role.as_str(),artifact)),
        )
    }
}

impl PackSelection {
    /// Explicit CPU FP32 full-context batch-one request for the chosen style.
    pub const fn cpu_full_context(style: TranscriptStyle) -> Self {
        Self {
            style,
            mode: PackMode::FullContext,
            precision: ModelPrecision::Fp32,
            provider: ExecutionProviderChoice::Cpu,
            batch_size: 1,
        }
    }
}

#[cfg(v4_inference)]
impl VerifiedV4Graph {
    pub(crate) fn role(&self) -> ArtifactRole {
        self.role
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl QualifiedV4Pack {
    /// Load and verify a versioned local pack, without inference or download.
    pub fn load(dir: &Path) -> Result<Self> {
        VersionedPackDescriptor::load(dir)?.validate_in_dir(dir)
    }

    /// Immutable descriptor of the validated bytes.
    pub fn descriptor(&self) -> &VersionedPackDescriptor {
        &self.descriptor
    }

    /// Re-read the selected small tokenizer and verify the bytes passed to its
    /// parser; a validated pack snapshot alone does not protect mutable files.
    pub(crate) fn read_tokenizer_bytes(&self, style: TranscriptStyle) -> Result<Vec<u8>> {
        let role = match style {
            TranscriptStyle::Raw => ArtifactRole::RawTokenizer,
            TranscriptStyle::E2e => ArtifactRole::E2eTokenizer,
        };
        self.read_verified_artifact_bytes(role)
    }

    #[cfg(v4_inference)]
    pub(crate) fn read_graph_bytes(&self, role: ArtifactRole) -> Result<VerifiedV4Graph> {
        ensure!(
            !matches!(
                role,
                ArtifactRole::RawTokenizer | ArtifactRole::E2eTokenizer
            ),
            "tokenizer role is not an ONNX graph"
        );
        Ok(VerifiedV4Graph {
            role,
            bytes: self.read_verified_artifact_bytes(role)?,
        })
    }

    fn read_verified_artifact_bytes(&self, role: ArtifactRole) -> Result<Vec<u8>> {
        let artifact = self.artifact(role)?;
        read_artifact_bytes(&self.dir.join(&artifact.file), artifact)
    }

    fn artifact(&self, role: ArtifactRole) -> Result<&PackArtifact> {
        self.descriptor
            .artifacts
            .get(&role)
            .context("missing validated artifact")
    }

    /// Stable whole-pack content identity, separate from the legacy optimized
    /// encoder cache's source-file digest.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Validate supported selection and return the corresponding artifact paths.
    /// This method does not create or enable the v4 runtime.
    pub fn select(&self, request: PackSelection) -> Result<V4HeadFiles> {
        ensure!(
            request.mode == self.descriptor.mode
                && request.precision == self.descriptor.precision
                && request.provider == ExecutionProviderChoice::Cpu
                && request.batch_size == self.descriptor.abi.specification().max_batch_size,
            "unsupported v4 selection: require full-context FP32, explicit CPU, batch one"
        );
        ensure!(
            self.descriptor.styles.contains(&request.style),
            "selected style is not available"
        );
        self.selected_files(request.style)
    }

    fn selected_files(&self, style: TranscriptStyle) -> Result<V4HeadFiles> {
        let (decoder, joint, tokenizer) = match style {
            TranscriptStyle::Raw => (
                ArtifactRole::RawDecoder,
                ArtifactRole::RawJoint,
                ArtifactRole::RawTokenizer,
            ),
            TranscriptStyle::E2e => (
                ArtifactRole::E2eDecoder,
                ArtifactRole::E2eJoint,
                ArtifactRole::E2eTokenizer,
            ),
        };
        let mut hash = Sha256::new();
        hash_field(&mut hash, b"gigastt/versioned-pack/selection-v1");
        hash_field(&mut hash, self.identity.as_bytes());
        hash_field(&mut hash, style.as_str().as_bytes());
        let path = |role: ArtifactRole| -> Result<PathBuf> {
            Ok(self.dir.join(&self.artifact(role)?.file))
        };
        Ok(V4HeadFiles {
            encoder: path(ArtifactRole::Encoder)?,
            decoder: path(decoder)?,
            joint: path(joint)?,
            tokenizer: path(tokenizer)?,
            cache_identity: hex_lower(&hash.finalize()),
        })
    }
}
