//! Common checks and canonical identity encoding for versioned artifacts.
use super::*;

pub(super) const V4_RNNT: (PackFamily, PackHead) = (PackFamily::GigaamV4, PackHead::Rnnt);
pub(super) const V4_CTC: (PackFamily, PackHead) = (PackFamily::GigaamV4, PackHead::Ctc);
pub(super) const MULTILINGUAL_V2: (PackFamily, PackHead) =
    (PackFamily::GigaamMultilingualV2, PackHead::Rnnt);

pub(super) fn cpu_fp32(precision: ModelPrecision, provider: &str) -> bool {
    precision == ModelPrecision::Fp32 && provider == "cpu"
}

pub(super) fn both_styles(styles: &[TranscriptStyle]) -> bool {
    styles.len() == 2
        && styles.contains(&TranscriptStyle::Raw)
        && styles.contains(&TranscriptStyle::E2e)
}

impl PackProvenance {
    pub(super) fn matches(&self, repository: &str, revision: &str, checkpoint: &str) -> bool {
        self.source_repository == SOURCE_REPOSITORY
            && self.source_revision == SOURCE_REVISION
            && self.model_repository == repository
            && self.model_revision == revision
            && self.checkpoint_sha256 == checkpoint
            && self.license == "MIT"
    }
}

pub(super) fn read_manifest_text(dir: &Path) -> Result<String> {
    let path = dir.join(MANIFEST_FILE);
    let meta = std::fs::symlink_metadata(&path).context("missing versioned model pack manifest")?;
    ensure!(
        meta.is_file() && meta.len() <= MAX_DESCRIPTOR_BYTES,
        "versioned pack manifest must be a bounded regular file"
    );
    let mut text = String::new();
    std::fs::File::open(&path)?
        .take(MAX_DESCRIPTOR_BYTES + 1)
        .read_to_string(&mut text)?;
    Ok(text)
}

pub(super) fn read_artifact_bytes(path: &Path, artifact: &PackArtifact) -> Result<Vec<u8>> {
    let meta = std::fs::symlink_metadata(path)?;
    ensure!(
        meta.is_file() && meta.len() == artifact.bytes,
        "artifact is not a regular file of the verified size"
    );
    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == artifact.bytes,
        "artifact changed before reading"
    );
    let mut bytes = Vec::new();
    let limit = artifact
        .bytes
        .checked_add(1)
        .context("artifact size overflow")?;
    bytes
        .try_reserve_exact(usize::try_from(limit)?)
        .context("allocate verified artifact buffer")?;
    file.take(limit).read_to_end(&mut bytes)?;
    let mut hash = Sha256::new();
    hash.update(&bytes);
    ensure!(
        bytes.len() as u64 == artifact.bytes && hex_lower(&hash.finalize()) == artifact.sha256,
        "artifact bytes changed after pack validation"
    );
    Ok(bytes)
}

pub(super) fn valid_basename(name: &str) -> bool {
    !name.eq_ignore_ascii_case(MANIFEST_FILE)
        && name.len() <= 255
        && name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && !name.ends_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(super) fn valid_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn verify_artifact(path: &Path, artifact: &PackArtifact) -> Result<()> {
    let meta = std::fs::symlink_metadata(path).context("artifact missing")?;
    ensure!(
        meta.is_file() && meta.len() == artifact.bytes,
        "artifact must be a regular file with the declared size"
    );
    let file = std::fs::File::open(path)?;
    let current = file.metadata()?;
    ensure!(
        current.is_file() && current.len() == artifact.bytes,
        "artifact changed before verification"
    );
    let limit = artifact
        .bytes
        .checked_add(1)
        .context("artifact size overflow")?;
    let (bytes, digest) = crate::model::hash_reader(file.take(limit))?;
    ensure!(
        bytes == artifact.bytes,
        "artifact size changed while reading"
    );
    ensure!(digest == artifact.sha256, "artifact SHA-256 mismatch");
    Ok(())
}

pub(super) fn hash_provenance(hash: &mut Sha256, source: &PackProvenance) {
    hash_field(hash, source.source_repository.as_bytes());
    hash_field(hash, source.source_revision.as_bytes());
    hash_field(hash, source.model_repository.as_bytes());
    hash_field(hash, source.model_revision.as_bytes());
    hash_field(hash, source.checkpoint_sha256.as_bytes());
    hash_field(hash, source.license.as_bytes());
}

pub(super) fn hash_field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

/// Filenames locate artifacts locally. Only the role and exact content
/// contribute to the identity, in the profile's established role order.
pub(super) fn hash_artifact(hash: &mut Sha256, role: &str, artifact: &PackArtifact) {
    hash_field(hash, role.as_bytes());
    hash_field(hash, &artifact.bytes.to_le_bytes());
    hash_field(hash, artifact.sha256.as_bytes());
}

pub(super) fn pack_identity<'a>(
    prefix: &[u8],
    provenance: &PackProvenance,
    artifacts: impl Iterator<Item = (&'static str, &'a PackArtifact)>,
) -> String {
    let mut hash = Sha256::new();
    hash_field(&mut hash, prefix);
    hash_provenance(&mut hash, provenance);
    for (role, artifact) in artifacts {
        hash_artifact(&mut hash, role, artifact);
    }
    hex_lower(&hash.finalize())
}
