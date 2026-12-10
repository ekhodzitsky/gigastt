//! Exact PCM fixture decoding and deterministic canonical RIFF/WAVE serialization.

use anyhow::{Context, Result, ensure};
use std::convert::TryInto;

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .context("truncated WAV field")?
            .try_into()?,
    ))
}

fn u16_at(bytes: &[u8], offset: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        bytes
            .get(offset..offset + 2)
            .context("truncated WAV field")?
            .try_into()?,
    ))
}

fn check_fmt(bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() >= 16
            && u16_at(bytes, 0)? == 1
            && u16_at(bytes, 2)? == 1
            && u32_at(bytes, 4)? == 16000
            && u16_at(bytes, 14)? == 16,
        "unexpected fixture PCM format"
    );
    Ok(())
}

/// Return complete PCM frames from the first data chunk following the format.
pub fn pcm_frames(bytes: &[u8]) -> Result<&[u8]> {
    ensure!(
        bytes.get(..4) == Some(b"RIFF") && bytes.get(8..12) == Some(b"WAVE"),
        "invalid WAV fixture"
    );
    let end = usize::try_from(u32_at(bytes, 4)?)?
        .checked_add(8)
        .context("invalid RIFF size")?;
    ensure!(end <= bytes.len(), "truncated RIFF fixture");
    let mut offset = 12;
    let mut has_fmt = false;
    while offset + 8 <= end {
        let size = usize::try_from(u32_at(bytes, offset + 4)?)?;
        let start = offset + 8;
        let finish = start.checked_add(size).context("invalid WAV chunk size")?;
        let chunk = bytes.get(start..finish).context("truncated WAV chunk")?;
        ensure!(finish <= end, "WAV chunk outside RIFF");
        match &bytes[offset..offset + 4] {
            b"fmt " => {
                check_fmt(chunk)?;
                has_fmt = true;
            }
            b"data" => {
                ensure!(
                    has_fmt && chunk.len() % 2 == 0,
                    "unexpected fixture PCM format"
                );
                return Ok(chunk);
            }
            _ => {}
        }
        offset = finish + (size % 2);
    }
    anyhow::bail!("missing WAV PCM data")
}

/// Match Python wave's 44-byte canonical PCM header, preserving exact workload SHA-256.
pub fn encode_pcm(frames: &[u8]) -> Result<Vec<u8>> {
    let size = u32::try_from(frames.len())?;
    ensure!(
        size % 2 == 0 && size <= u32::MAX - 36,
        "invalid PCM frame count"
    );
    let mut wav = Vec::with_capacity(frames.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(size + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.extend_from_slice(frames);
    Ok(wav)
}
