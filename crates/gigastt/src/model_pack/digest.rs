//! Byte identities and bounded hashing shared by pack creation and installation.

use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, Write};

pub const CHUNK: usize = 1024 * 1024;
pub const MAX_ARCHIVE_BYTES: u64 = 2_000_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Payload {
    pub size: u64,
    pub sha256: String,
    pub data: Option<Vec<u8>>,
}

impl Payload {
    pub fn bytes(data: Vec<u8>) -> Self {
        Self {
            size: data.len() as u64,
            sha256: digest(&data),
            data: Some(data),
        }
    }

    pub fn pinned(size: u64, sha256: &str) -> Result<Self> {
        Ok(Self {
            size,
            sha256: expected_digest(sha256)?,
            data: None,
        })
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn digest(bytes: &[u8]) -> String {
    hex(Sha256::digest(bytes).as_slice())
}

pub fn expected_digest(value: &str) -> Result<String> {
    ensure!(
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "Expected SHA-256 must contain exactly 64 hexadecimal characters"
    );
    Ok(value.to_ascii_lowercase())
}

pub fn transfer(
    source: &mut impl Read,
    output: &mut impl Write,
    expected: &Payload,
    name: &str,
) -> Result<()> {
    let mut hash = Sha256::new();
    let mut remaining = expected.size;
    let mut buffer = vec![0; CHUNK];
    while remaining > 0 {
        let limit = remaining.min(CHUNK as u64) as usize;
        let count = source.read(&mut buffer[..limit])?;
        ensure!(count != 0, "Truncated payload: {name}");
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    ensure!(
        hex(hash.finalize().as_slice()) == expected.sha256,
        "Payload digest mismatch: {name}"
    );
    Ok(())
}

pub fn archive_digest(stream: &mut (impl Read + Seek)) -> Result<String> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK];
    let mut total = 0;
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(
            total <= MAX_ARCHIVE_BYTES,
            "Archive exceeds compressed size limit"
        );
        hash.update(&buffer[..count]);
    }
    stream.rewind()?;
    Ok(hex(hash.finalize().as_slice()))
}

pub(crate) struct HashWriter<W> {
    output: W,
    size: u64,
    hash: Sha256,
}

impl<W> HashWriter<W> {
    pub(crate) fn new(output: W) -> Self {
        Self {
            output,
            size: 0,
            hash: Sha256::new(),
        }
    }

    pub(crate) fn finish(self) -> (u64, String) {
        (self.size, hex(self.hash.finalize().as_slice()))
    }
}

impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        let size = self
            .size
            .checked_add(buffer.len() as u64)
            .filter(|size| *size <= MAX_ARCHIVE_BYTES)
            .ok_or_else(|| std::io::Error::other("Archive exceeds compressed size limit"))?;
        self.output.write_all(buffer)?;
        self.size = size;
        self.hash.update(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.output.flush()
    }
}

pub(crate) struct HashReader<R> {
    input: R,
    size: u64,
    hash: Sha256,
}

impl<R> HashReader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            input,
            size: 0,
            hash: Sha256::new(),
        }
    }

    pub(crate) fn finish(self) -> String {
        hex(self.hash.finalize().as_slice())
    }
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        let count = self.input.read(output)?;
        self.size += count as u64;
        if self.size > MAX_ARCHIVE_BYTES {
            return Err(std::io::Error::other(
                "Archive exceeds compressed size limit",
            ));
        }
        self.hash.update(&output[..count]);
        Ok(count)
    }
}
