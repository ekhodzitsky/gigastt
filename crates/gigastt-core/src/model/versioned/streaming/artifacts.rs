//! Exact roles and release pins for the native v4 streaming RNNT profile.
use super::super::{valid_basename, valid_digest, verify_artifact};
use super::{StreamingArtifactRole, StreamingPackDescriptor};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, path::Path};

pub(super) const STREAMING_ROLES: [StreamingArtifactRole; 11] = [
    StreamingArtifactRole::Frontend,
    StreamingArtifactRole::Step,
    StreamingArtifactRole::RawDecoder,
    StreamingArtifactRole::RawJoint,
    StreamingArtifactRole::RawTokenizer,
    StreamingArtifactRole::E2eDecoder,
    StreamingArtifactRole::E2eJoint,
    StreamingArtifactRole::E2eTokenizer,
    StreamingArtifactRole::OfficialStateManifest,
    StreamingArtifactRole::OfficialManifestAlias,
    StreamingArtifactRole::OfficialSavedConfig,
];
#[derive(Clone, Copy)]
pub(super) struct StreamingPin<'a> {
    pub(super) role: StreamingArtifactRole,
    pub(super) bytes: u64,
    pub(super) sha256: &'a str,
}

// Exact qualified official dynamic CPU FP32 batch-one exports from the pinned
// checkpoint. The original JSON manifests and YAML are also verified as bytes;
// their whole/advance graph locators are not imported or executed by this ABI.
pub(super) const STREAMING_PINS: [StreamingPin<'static>; 11] = [
    StreamingPin {
        role: StreamingArtifactRole::Frontend,
        bytes: 3_228_802,
        sha256: "5fd2b06f0a83b1206d88b2a32c5785bcdf261005cc176aa65b74c4d94ca3ac84",
    },
    StreamingPin {
        role: StreamingArtifactRole::Step,
        bytes: 948_135_265,
        sha256: "75e57be63d3ed747d5e25985c86fbba406ad94b7dda7240659fa299598c3fac4",
    },
    StreamingPin {
        role: StreamingArtifactRole::E2eDecoder,
        bytes: 4_599_970,
        sha256: "087ea392f825547ecc707e37f091d31ab211ec3ca2ee23dd86298d07621d4545",
    },
    StreamingPin {
        role: StreamingArtifactRole::E2eJoint,
        bytes: 2_712_938,
        sha256: "4964b0a350f35c78da1d100705b83fe05dfdf95e8535b970192985385f366ed7",
    },
    StreamingPin {
        role: StreamingArtifactRole::RawDecoder,
        bytes: 4_599_970,
        sha256: "2881cef81aa7f1e559293306bdbc2059be209065f6ce4ac45140b1c818cc8879",
    },
    StreamingPin {
        role: StreamingArtifactRole::RawJoint,
        bytes: 2_712_938,
        sha256: "38815775659e398cf9b0d977b92707557f2dcaea73c482233b7d5c6fb86fe95f",
    },
    StreamingPin {
        role: StreamingArtifactRole::E2eTokenizer,
        bytes: 14_686,
        sha256: "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
    },
    StreamingPin {
        role: StreamingArtifactRole::RawTokenizer,
        bytes: 15_374,
        sha256: "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
    },
    StreamingPin {
        role: StreamingArtifactRole::OfficialStateManifest,
        bytes: 6_328,
        sha256: "879597716d08ec7ad2631a87e5c5e18fc265cfc7fb33c729cb32223e69cfb372",
    },
    StreamingPin {
        role: StreamingArtifactRole::OfficialManifestAlias,
        bytes: 6_328,
        sha256: "879597716d08ec7ad2631a87e5c5e18fc265cfc7fb33c729cb32223e69cfb372",
    },
    StreamingPin {
        role: StreamingArtifactRole::OfficialSavedConfig,
        bytes: 1_789,
        sha256: "f7d32c94c7de7fe0e414232cf80caf0f16aaf3ff3581980cc73760737aa9185a",
    },
];

impl StreamingPackDescriptor {
    pub(super) fn validate_artifacts(&self) -> Result<()> {
        ensure!(
            self.artifacts.len() == STREAMING_ROLES.len(),
            "streaming pack must declare exactly eleven artifact roles"
        );
        let mut names = BTreeSet::new();
        for role in STREAMING_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .with_context(|| format!("missing streaming artifact role {}", role.as_str()))?;
            ensure!(
                valid_basename(&artifact.file),
                "streaming artifact {} must use a safe basename",
                role.as_str()
            );
            ensure!(
                names.insert(artifact.file.to_ascii_lowercase()),
                "duplicate streaming artifact basename"
            );
            ensure!(
                artifact.bytes > 0 && valid_digest(&artifact.sha256),
                "invalid size or SHA-256 for streaming artifact {}",
                role.as_str()
            );
        }
        Ok(())
    }

    /// Check every declaration before touching any artifact.
    pub(super) fn verify_artifacts(&self, dir: &Path, pins: &[StreamingPin<'_>]) -> Result<()> {
        for role in STREAMING_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .context("missing required streaming artifact")?;
            let pin = pins
                .iter()
                .find(|p| p.role == role)
                .context("missing qualified streaming artifact pin")?;
            ensure!(
                artifact.bytes == pin.bytes && artifact.sha256 == pin.sha256,
                "artifact {} is not qualified by the v4 streaming profile",
                role.as_str()
            );
        }
        for role in STREAMING_ROLES {
            let artifact = self
                .artifacts
                .get(&role)
                .context("missing required streaming artifact")?;
            verify_artifact(&dir.join(&artifact.file), artifact)
                .with_context(|| format!("invalid {} streaming artifact", role.as_str()))?;
        }

        Ok(())
    }
}
