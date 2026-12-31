//! Bounded manifest and external initializer I/O shared by both Multilingual-v2 profiles.
use super::*;
use serde::de::{MapAccess, Visitor};
use std::fs::{File, OpenOptions};

pub(in super::super) fn read_manifest(dir: &Path) -> Result<String> {
    let mut manifest = String::new();
    open_regular(&dir.join(MANIFEST_FILE), MAX_DESCRIPTOR_BYTES)?
        .take(MAX_DESCRIPTOR_BYTES + 1)
        .read_to_string(&mut manifest)?;
    Ok(manifest)
}

pub(in super::super) fn read_index(
    dir: &Path,
    index: &PackArtifact,
    names: BTreeSet<String>,
    totals: (usize, u64),
) -> Result<BTreeMap<String, FilePin>> {
    // Both descriptors pin the index size and digest before this read.
    let data = checked_bytes(&dir.join(&index.file), index.bytes, &index.sha256)?;
    parse_external_index(&data, totals.0, totals.1, names)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct FilePin {
    pub(in super::super) bytes: u64,
    pub(in super::super) sha256: String,
}

struct IndexVisitor {
    expected_count: usize,
    expected_bytes: u64,
    names: BTreeSet<String>,
}
impl<'de> Visitor<'de> for IndexVisitor {
    type Value = BTreeMap<String, FilePin>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a bounded map of unique external initializer basenames")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Self::Value, A::Error> {
        use serde::de::Error as _;
        let mut files = BTreeMap::new();
        let mut bytes = 0u64;
        while let Some((name, pin)) = map.next_entry::<String, FilePin>()? {
            if files.len() >= self.expected_count
                || !valid_basename(&name)
                || !self.names.insert(name.to_ascii_lowercase())
                || pin.bytes == 0
                || !valid_digest(&pin.sha256)
            {
                return Err(A::Error::custom(
                    "invalid, duplicate, or excessive initializer declaration",
                ));
            }
            bytes = bytes
                .checked_add(pin.bytes)
                .filter(|&n| n <= self.expected_bytes)
                .ok_or_else(|| A::Error::custom("bounded initializer byte total exceeded"))?;
            files.insert(name, pin);
        }
        if files.len() == self.expected_count && bytes == self.expected_bytes {
            Ok(files)
        } else {
            Err(A::Error::custom(
                "unexpected initializer count or byte total",
            ))
        }
    }
}

pub(super) fn parse_external_index(
    bytes: &[u8],
    expected_count: usize,
    expected_bytes: u64,
    names: BTreeSet<String>,
) -> Result<BTreeMap<String, FilePin>> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let files = serde::Deserializer::deserialize_map(
        &mut de,
        IndexVisitor {
            expected_count,
            expected_bytes,
            names,
        },
    )?;
    de.end()?;
    Ok(files)
}

fn open_regular(path: &Path, max: u64) -> Result<File> {
    let meta = std::fs::symlink_metadata(path).context("missing Multilingual-v2 pack file")?;
    ensure!(
        meta.is_file() && meta.len() <= max,
        "pack file must be a bounded regular file"
    );
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    let opened = file.metadata()?;
    ensure!(
        opened.is_file() && opened.len() == meta.len(),
        "pack file changed before opening"
    );
    Ok(file)
}

fn open_exact(path: &Path, length: u64) -> Result<(File, u64)> {
    let file = open_regular(path, length)?;
    ensure!(file.metadata()?.len() == length, "pack file size mismatch");
    let limit = length.checked_add(1).context("pack file size overflow")?;
    Ok((file, limit))
}

pub(in super::super) fn checked_bytes(path: &Path, length: u64, digest: &str) -> Result<Vec<u8>> {
    let (reader, limit) = open_exact(path, length)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(limit)?)
        .context("allocate verified pack bytes")?;
    reader.take(limit).read_to_end(&mut bytes)?;
    let mut hash = Sha256::new();
    hash.update(&bytes);
    ensure!(
        bytes.len() as u64 == length && hex_lower(&hash.finalize()) == digest,
        "pack file changed or SHA-256 mismatch"
    );
    Ok(bytes)
}

#[cfg(any(test, v4_inference))]
pub(in super::super) fn read_checked(path: &Path, pin: &FilePin) -> Result<Vec<u8>> {
    checked_bytes(path, pin.bytes, &pin.sha256)
}

pub(in super::super) fn verify_file(path: &Path, bytes: u64, sha256: &str) -> Result<()> {
    let (reader, limit) = open_exact(path, bytes)?;
    let (count, digest) = crate::model::hash_reader(reader.take(limit))?;
    ensure!(
        count == bytes && digest == sha256,
        "pack file changed or SHA-256 mismatch"
    );
    Ok(())
}
