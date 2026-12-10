//! Bound the pinned WAV input and independently verify its sample layout.
use super::{RATE, SAMPLES, WAV_SHA256};
use anyhow::{Context, Result, ensure};
use std::{fs::File, io::Read, path::Path};

const WAV_BYTES: usize = 128078;

pub fn read_fixture(path: &Path) -> Result<Vec<u8>> {
    let source = File::open(path)?;
    ensure!(
        source.metadata()?.is_file(),
        "Fixture must be a regular file"
    );
    let mut bytes = Vec::with_capacity(WAV_BYTES);
    source
        .take((WAV_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() == WAV_BYTES && crate::sha256(&bytes) == WAV_SHA256,
        "Golos fixture checksum differs"
    );
    Ok(bytes)
}

fn u16_at(bytes: &[u8], offset: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        bytes
            .get(offset..offset + 2)
            .context("Truncated WAV field")?
            .try_into()?,
    ))
}

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .context("Truncated WAV field")?
            .try_into()?,
    ))
}

fn check_format(bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() >= 16
            && u16_at(bytes, 0)? == 1
            && u16_at(bytes, 2)? == 1
            && u32_at(bytes, 4)? == RATE
            && u32_at(bytes, 8)? == RATE * 2
            && u16_at(bytes, 12)? == 2
            && u16_at(bytes, 14)? == 16,
        "unexpected fixture format"
    );
    Ok(())
}

pub fn parse_pcm(bytes: &[u8]) -> Result<&[u8]> {
    ensure!(
        bytes.get(..4) == Some(b"RIFF")
            && bytes.get(8..12) == Some(b"WAVE")
            && u32_at(bytes, 4)? as usize + 8 == bytes.len(),
        "invalid WAV container"
    );
    let mut offset = 12;
    let mut format = false;
    let mut pcm = None;
    while offset < bytes.len() {
        let id = bytes
            .get(offset..offset + 4)
            .context("Truncated WAV chunk")?;
        let size = u32_at(bytes, offset + 4)? as usize;
        let start = offset + 8;
        let end = start.checked_add(size).context("Invalid WAV chunk size")?;
        let payload = bytes
            .get(start..end)
            .context("Truncated WAV chunk payload")?;
        match id {
            b"fmt " => {
                ensure!(!format, "Duplicate WAV format");
                check_format(payload)?;
                format = true;
            }
            b"data" => {
                ensure!(
                    pcm.is_none() && payload.len() == SAMPLES * 2,
                    "unexpected fixture format"
                );
                pcm = Some(payload);
            }
            _ => {}
        }
        offset = end.checked_add(size % 2).context("Invalid WAV alignment")?;
    }
    ensure!(format && offset == bytes.len(), "unexpected fixture format");
    pcm.context("Missing WAV data")
}
