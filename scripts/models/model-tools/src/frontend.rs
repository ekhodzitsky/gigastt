//! Reconstruct the exact qualified frontend from a pinned safetensors checkpoint.
use crate::{digest, present};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const CHECKPOINT: &str = "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a";
const PREFIX: &str = "model.preprocessor.featurizer.0.";
const WINDOW: usize = 320;
const FREQUENCIES: usize = 161;
const MEL_BINS: usize = 64;

fn header(input: &mut (impl Read + Seek)) -> Result<(Value, u64)> {
    input.seek(SeekFrom::Start(0))?;
    let mut size = [0; 8];
    input.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    ensure!(
        size <= 64 * 1024 * 1024,
        "unexpected safetensors header size"
    );
    let mut buffer = vec![0; usize::try_from(size)?];
    input.read_exact(&mut buffer)?;
    Ok((serde_json::from_slice(&buffer)?, size + 8))
}

fn tensor(
    input: &mut (impl Read + Seek),
    index: &(Value, u64),
    name: &str,
    shape: &[usize],
) -> Result<Vec<u8>> {
    let (header, start) = index;
    let entry = &header[format!("{PREFIX}{name}")];
    let actual_shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())?;
    ensure!(
        entry["dtype"] == "F32" && actual_shape == shape,
        "unexpected qualified frontend tensor shape or dtype"
    );
    let offsets: [u64; 2] = serde_json::from_value(entry["data_offsets"].clone())?;
    let expected = shape.iter().product::<usize>() * 4;
    ensure!(
        offsets[1].checked_sub(offsets[0]) == Some(expected as u64),
        "invalid qualified frontend tensor length"
    );
    let offset = start
        .checked_add(offsets[0])
        .ok_or_else(|| anyhow::anyhow!("tensor offset overflow"))?;
    input.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0; expected];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn reconstruct(input: &mut (impl Read + Seek)) -> Result<Vec<u8>> {
    let index = header(input)?;
    let mut output = tensor(input, &index, "spectrogram.window", &[WINDOW])?;
    let filter = tensor(input, &index, "mel_scale.fb", &[FREQUENCIES, MEL_BINS])?;
    for mel in 0..MEL_BINS {
        for frequency in 0..FREQUENCIES {
            let offset = (frequency * MEL_BINS + mel) * 4;
            output.extend_from_slice(&filter[offset..offset + 4]);
        }
    }
    Ok(output)
}

fn write_exact(output: &Path, result: &[u8]) -> Result<()> {
    if present(output)? {
        ensure!(
            fs::read(output)? == result,
            "refusing to replace a different existing output"
        );
    } else {
        use std::io::Write;
        File::create_new(output)?.write_all(result)?;
    }
    Ok(())
}

pub fn extract(checkpoint: &Path, output: &Path) -> Result<String> {
    ensure!(
        digest(checkpoint)? == CHECKPOINT,
        "checkpoint does not match the qualified v4 revision"
    );
    let result = reconstruct(&mut File::open(checkpoint)?)?;
    write_exact(output, &result)?;
    digest(output)
}

#[cfg(test)]
mod tests;
