//! Deterministic USTAR/gzip writer and bounded regular-file archive verifier.
use crate::digest::{CHUNK, HashReader, archive_digest, expected_digest, hash_reader, transfer};
use crate::filesystem::{create_output, regular_reader, set_mode};
use crate::{MANIFEST, MAX_ARCHIVE_BYTES, RUNTIME_FILES, member_limit};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, GzBuilder, bufread::GzDecoder};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Cursor, Read, Write},
    path::{Path, PathBuf},
};

const BLOCK: usize = 512;
const RECORD: u64 = 10240;

pub enum PayloadData {
    Bytes(Vec<u8>),
    Path(PathBuf),
}

pub struct Payload {
    pub name: &'static str,
    pub size: u64,
    pub sha256: String,
    pub data: PayloadData,
}

impl Payload {
    pub fn from_bytes(name: &'static str, bytes: Vec<u8>) -> Self {
        Self {
            name,
            size: bytes.len() as u64,
            sha256: crate::digest::hash_bytes(&bytes),
            data: PayloadData::Bytes(bytes),
        }
    }

    pub fn pinned_file(name: &'static str, path: &Path, expected: &str) -> Result<Self> {
        let mut file = regular_reader(path)?;
        let (size, sha256) = hash_reader(&mut file, member_limit(name)?)?;
        ensure!(size > 0, "Empty payload: {name}");
        ensure!(
            sha256 == expected_digest(expected)?,
            "Pinned source digest mismatch: {}",
            path.display()
        );
        Ok(Self {
            name,
            size,
            sha256,
            data: PayloadData::Path(path.to_owned()),
        })
    }
}

fn padding(size: u64) -> usize {
    ((BLOCK as u64 - size % BLOCK as u64) % BLOCK as u64) as usize
}

fn end_padding(total: u64) -> usize {
    let end = (2 * BLOCK) as u64;
    (end + (RECORD - (total + end) % RECORD) % RECORD) as usize
}

fn validate_size(name: &str, size: u64) -> Result<()> {
    ensure!(
        size > 0 && size <= member_limit(name)?,
        "Invalid member size: {name}"
    );
    Ok(())
}

fn header(name: &str, size: u64) -> Result<[u8; BLOCK]> {
    validate_size(name, size)?;
    let mut bytes = [0; BLOCK];
    bytes[..name.len()].copy_from_slice(name.as_bytes());
    bytes[100..108].copy_from_slice(b"0000644\0");
    bytes[108..116].copy_from_slice(b"0000000\0");
    bytes[116..124].copy_from_slice(b"0000000\0");
    bytes[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
    bytes[136..148].copy_from_slice(b"00000000000\0");
    bytes[148..156].fill(b' ');
    bytes[156] = b'0';
    bytes[257..263].copy_from_slice(b"ustar\0");
    bytes[263..265].copy_from_slice(b"00");
    let checksum: u64 = bytes.iter().map(|byte| u64::from(*byte)).sum();
    bytes[148..156].copy_from_slice(format!("{checksum:06o}\0 ").as_bytes());
    Ok(bytes)
}

fn write_payload(output: &mut impl Write, payload: &Payload) -> Result<()> {
    let actual = match &payload.data {
        PayloadData::Bytes(bytes) => transfer(&mut Cursor::new(bytes), output, payload.size)?,
        PayloadData::Path(path) => {
            let mut file = regular_reader(path)?;
            ensure!(
                file.metadata()?.len() == payload.size,
                "Source size changed: {}",
                payload.name
            );
            let actual = transfer(&mut file, output, payload.size)?;
            ensure!(file.read(&mut [0])? == 0, "Source grew: {}", payload.name);
            actual
        }
    };
    ensure!(
        actual == payload.sha256,
        "Source digest changed: {}",
        payload.name
    );
    Ok(())
}

pub fn write_archive(output: impl Write, payloads: &[Payload]) -> Result<()> {
    let mut gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(output, Compression::new(6));
    let mut total = 0;
    for payload in payloads {
        gzip.write_all(&header(payload.name, payload.size)?)?;
        write_payload(&mut gzip, payload)?;
        gzip.write_all(&vec![0; padding(payload.size)])?;
        total += BLOCK as u64 + payload.size + padding(payload.size) as u64;
    }
    gzip.write_all(&vec![0; end_padding(total)])?;
    gzip.finish()?.flush()?;
    Ok(())
}

fn octal(field: &[u8]) -> Result<u64> {
    let value = std::str::from_utf8(field)?.trim_matches([' ', '\0']);
    ensure!(
        !value.is_empty() && value.bytes().all(|byte| (b'0'..=b'7').contains(&byte)),
        "Invalid USTAR number"
    );
    Ok(u64::from_str_radix(value, 8)?)
}

fn name_field(bytes: &[u8]) -> Result<&str> {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    ensure!(
        bytes[end..].iter().all(|&byte| byte == 0),
        "Invalid member name field"
    );
    let name = std::str::from_utf8(&bytes[..end])?;
    member_limit(name)?;
    Ok(name)
}

fn regular_type(kind: u8) -> bool {
    matches!(kind, b'0' | 0)
}

fn header_checksum(bytes: &[u8; BLOCK]) -> u64 {
    bytes
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if (148..156).contains(&index) {
                u64::from(b' ')
            } else {
                u64::from(value)
            }
        })
        .sum()
}

fn validate_header(bytes: &[u8; BLOCK]) -> Result<(&str, u64)> {
    ensure!(
        octal(&bytes[148..156])? == header_checksum(bytes),
        "Invalid USTAR checksum"
    );
    ensure!(
        regular_type(bytes[156]),
        "Only bounded regular-file members are accepted"
    );
    ensure!(
        bytes[157..257].iter().all(|&byte| byte == 0),
        "Unexpected member link metadata"
    );
    ensure!(
        &bytes[257..263] == b"ustar\0" && bytes[345..500].iter().all(|&byte| byte == 0),
        "Only flat USTAR members are accepted"
    );
    let name = name_field(&bytes[..100])?;
    let size = octal(&bytes[124..136])?;
    validate_size(name, size)?;
    Ok((name, size))
}

fn require_zeros(source: &mut impl Read, count: usize) -> Result<()> {
    let mut bytes = vec![0; count];
    source.read_exact(&mut bytes)?;
    ensure!(bytes.iter().all(|&byte| byte == 0), "Invalid USTAR padding");
    Ok(())
}

fn archive_end(source: &mut impl Read) -> Result<()> {
    require_zeros(source, BLOCK)?;
    let mut tail = [0; BLOCK];
    let mut total = 0;
    loop {
        let count = source.read(&mut tail)?;
        if count == 0 {
            break;
        }
        total += count;
        ensure!(
            total <= RECORD as usize && tail[..count].iter().all(|&byte| byte == 0),
            "Unexpected archive tail"
        );
    }
    Ok(())
}

fn unpack_members(source: &mut impl Read, staging: &Path) -> Result<BTreeMap<String, String>> {
    let mut seen = BTreeMap::new();
    loop {
        let mut bytes = [0; BLOCK];
        source
            .read_exact(&mut bytes)
            .context("Truncated archive header")?;
        if bytes.iter().all(|&byte| byte == 0) {
            archive_end(source)?;
            break;
        }
        let (name, size) = validate_header(&bytes)?;
        ensure!(
            !seen.contains_key(name),
            "Unexpected or duplicate archive member"
        );
        // The name has already been checked against a fixed allowlist, never unpack arbitrary paths.
        let path = staging.join(name);
        let mut output = create_output(&path)?;
        let sha256 = transfer(source, &mut output, size)?;
        output.sync_all()?;
        set_mode(&path, 0o644)?;
        seen.insert(name.to_owned(), sha256);
        require_zeros(source, padding(size))?;
    }
    ensure!(seen.len() == 4, "Incomplete archive");
    Ok(seen)
}

fn verify_checksums(staging: &Path, actual: &BTreeMap<String, String>) -> Result<()> {
    let text = fs::read_to_string(staging.join("SHA256SUMS"))?;
    let mut declared = BTreeMap::new();
    for line in text.lines() {
        let (sha256, name) = line
            .split_once("  ")
            .context("Invalid internal checksum manifest")?;
        ensure!(
            RUNTIME_FILES.contains(&name)
                && expected_digest(sha256)? == sha256
                && !declared.contains_key(name),
            "Invalid internal checksum manifest"
        );
        declared.insert(name, sha256);
    }
    ensure!(declared.len() == 3, "Incomplete internal checksums");
    for (name, sha256) in declared {
        ensure!(
            actual.get(name).is_some_and(|value| value == sha256),
            "Internal SHA-256 mismatch: {name}"
        );
    }
    ensure!(
        fs::read(staging.join("manifest.toml"))? == MANIFEST.as_bytes(),
        "Unexpected model manifest layout"
    );
    fs::remove_file(staging.join("SHA256SUMS"))?;
    Ok(())
}

/// Verify the outer SHA before and while reading the same descriptor, then verify all inner hashes.
pub fn unpack_verified(archive: &Path, expected: &str, staging: &Path) -> Result<()> {
    let mut source = regular_reader(archive)?;
    ensure!(
        source.metadata()?.len() <= MAX_ARCHIVE_BYTES,
        "Archive exceeds size limit"
    );
    let expected = expected_digest(expected)?;
    ensure!(
        archive_digest(&mut source, MAX_ARCHIVE_BYTES)? == expected,
        "Archive SHA-256 mismatch"
    );
    let reader = BufReader::with_capacity(CHUNK, HashReader::new(source, MAX_ARCHIVE_BYTES));
    let mut gzip = GzDecoder::new(reader);
    let actual = unpack_members(&mut gzip, staging)?;
    // Reading through gzip end validates CRC; reject additional compressed members or trailing bytes.
    let mut reader = gzip.into_inner();
    ensure!(
        reader.fill_buf()?.is_empty(),
        "Unexpected trailing compressed bytes"
    );
    ensure!(
        reader.into_inner().finish() == expected,
        "Archive changed during verification"
    );
    verify_checksums(staging, &actual)
}

#[cfg(test)]
mod tests;
