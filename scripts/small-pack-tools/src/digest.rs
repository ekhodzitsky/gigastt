//! Streaming SHA-256 and bounded archive input hashing.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, Write};

pub const CHUNK: usize = 1024 * 1024;

pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(char::from(DIGITS[usize::from(byte >> 4)]));
        output.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    output
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    hex(Sha256::digest(bytes).as_slice())
}

pub fn expected_digest(value: &str) -> Result<String> {
    ensure!(
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "Expected SHA-256 must contain exactly 64 hexadecimal characters"
    );
    Ok(value.to_ascii_lowercase())
}

/// Hash a bounded reader without allocating its full contents.
pub fn hash_reader(reader: &mut impl Read, limit: u64) -> Result<(u64, String)> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK];
    let mut total = 0;
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(total <= limit, "Payload exceeds size limit");
        hash.update(&buffer[..count]);
    }
    Ok((total, hex(hash.finalize().as_slice())))
}

/// Copy exactly the declared payload size, failing on early EOF.
pub fn transfer(source: &mut impl Read, output: &mut impl Write, size: u64) -> Result<String> {
    let mut remaining = size;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK];
    while remaining > 0 {
        let wanted = remaining.min(CHUNK as u64) as usize;
        let count = source.read(&mut buffer[..wanted])?;
        ensure!(count > 0, "Truncated payload");
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    Ok(hex(hash.finalize().as_slice()))
}

pub fn archive_digest(source: &mut (impl Read + Seek), limit: u64) -> Result<String> {
    source.rewind()?;
    let (_, sha256) = hash_reader(source, limit)?;
    source.rewind()?;
    Ok(sha256)
}

pub struct HashReader<R> {
    source: R,
    remaining: u64,
    hash: Sha256,
}

impl<R> HashReader<R> {
    pub fn new(source: R, limit: u64) -> Self {
        Self {
            source,
            remaining: limit,
            hash: Sha256::new(),
        }
    }

    pub fn finish(self) -> String {
        hex(self.hash.finalize().as_slice())
    }
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        let count = self.source.read(output)?;
        self.remaining = self
            .remaining
            .checked_sub(count as u64)
            .ok_or_else(|| std::io::Error::other("Archive exceeds size limit"))?;
        self.hash.update(&output[..count]);
        Ok(count)
    }
}
