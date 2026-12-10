//! Exact asset identities and bounded regular-file hashing.

use super::{MAX_ASSET_BYTES, MAX_METADATA_BYTES};
use crate::model_pack::{
    digest::{CHUNK, hex},
    filesystem::regular_reader,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AssetPin {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AssetIdentity {
    pub id: u64,
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

impl AssetIdentity {
    pub fn new(id: u64, pin: &AssetPin) -> Self {
        Self {
            id,
            name: pin.name.clone(),
            bytes: pin.bytes,
            sha256: pin.sha256.clone(),
        }
    }
}

pub type Pins = BTreeMap<String, AssetPin>;
pub type Identities = BTreeMap<String, AssetIdentity>;

pub(crate) fn sha_value(value: &str) -> Result<()> {
    ensure!(
        value.len() == 64
            && value
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f')),
        "Invalid SHA-256"
    );
    Ok(())
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub(crate) fn content_pin(pin: &AssetPin, expected: &str) -> Result<()> {
    ensure!(
        pin.name == expected && valid_name(expected),
        "Unexpected or invalid release asset name"
    );
    ensure!(
        pin.bytes > 0 && pin.bytes <= MAX_ASSET_BYTES,
        "Invalid asset size"
    );
    sha_value(&pin.sha256)
}

pub(crate) fn read_metadata(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    regular_reader(path)?
        .take(MAX_METADATA_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= MAX_METADATA_BYTES,
        "Oversized release metadata"
    );
    Ok(bytes)
}

pub fn file_pin(path: &Path) -> Result<AssetPin> {
    let mut file = regular_reader(path)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid release asset name"))?;
    pin_open_file(name, &mut file)
}

pub(crate) fn pin_open_file(name: &str, file: &mut File) -> Result<AssetPin> {
    let bytes = file.metadata()?.len();
    ensure!(bytes > 0 && bytes <= MAX_ASSET_BYTES, "Invalid asset size");
    let mut buffer = vec![0; CHUNK];
    let mut hash = Sha256::new();
    let mut total = 0;
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(total <= bytes, "Release file changed during hashing");
        hash.update(&buffer[..count]);
    }
    ensure!(total == bytes, "Release file changed during hashing");
    file.rewind()?;
    let pin = AssetPin {
        name: name.to_owned(),
        bytes,
        sha256: hex(hash.finalize().as_slice()),
    };
    content_pin(&pin, name)?;
    Ok(pin)
}
