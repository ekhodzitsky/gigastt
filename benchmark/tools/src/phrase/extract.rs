//! Bounded PCM16 extraction and byte-exact provenance.
use super::alignment::{RATE, window_starts};
use crate::wav::{Format, PcmReader, write_mono_pcm16};
use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufReader, Read},
    path::Path,
};

pub fn digest(path: &Path) -> Result<String> {
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut sha = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let len = reader.read(&mut buffer)?;
        if len == 0 {
            break;
        }
        sha.update(&buffer[..len]);
    }
    Ok(sha
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

pub fn source(path: &Path) -> Result<PcmReader> {
    let reader = PcmReader::open(path)?;
    ensure!(
        reader.format
            == Format {
                channels: 1,
                rate: RATE as u32,
                width: 2
            },
        "expected mono 16 kHz uncompressed PCM16 WAV; no resampling is performed"
    );
    Ok(reader)
}

#[derive(Clone, Serialize)]
pub struct Window {
    pub file: String,
    pub start: u64,
    pub end: u64,
    pub pcm_sha256: String,
}

/// Create a new output directory only after validating source and all offsets.
pub fn extract(path: &Path, output: &Path, positions: &[f64]) -> Result<Vec<Window>> {
    let mut reader = source(path)?;
    let starts = window_starts(positions, reader.frames)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(output)?;
    let mut rows = Vec::new();
    for start in starts {
        let pcm = reader.read_frames(start * RATE, 24 * RATE)?;
        ensure!(pcm.len() == 24 * RATE as usize * 2, "truncated source PCM");
        let file = format!("window-{start}-{}.wav", start + 24);
        write_mono_pcm16(&output.join(&file), RATE as u32, &pcm)?;
        let hash = Sha256::digest(&pcm)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        rows.push(Window {
            file,
            start,
            end: start + 24,
            pcm_sha256: hash,
        });
    }
    Ok(rows)
}
