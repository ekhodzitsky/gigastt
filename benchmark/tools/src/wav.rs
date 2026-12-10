//! Read PCM WAV timing metadata and construct the exact long-fixture bytes.
use crate::create_parent;
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub channels: u16,
    pub width: u16,
    pub rate: u32,
}

pub struct Wav {
    pub format: Format,
    pub data: Vec<u8>,
}

impl Wav {
    pub fn duration(&self) -> f64 {
        let frame_bytes = usize::from(self.format.channels) * usize::from(self.format.width);
        (self.data.len() / frame_bytes) as f64 / f64::from(self.format.rate)
    }
}

fn le16(bytes: &[u8], offset: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        bytes
            .get(offset..offset + 2)
            .context("truncated WAV field")?
            .try_into()?,
    ))
}

fn le32(bytes: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .context("truncated WAV field")?
            .try_into()?,
    ))
}

fn parse_format(bytes: &[u8]) -> Result<Format> {
    let codec = le16(bytes, 0)?;
    if codec == 0xfffe {
        // PCM subformat of WAVE_FORMAT_EXTENSIBLE (little-endian GUID).
        let pcm = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
        ensure!(
            bytes.get(24..40) == Some(pcm.as_slice()),
            "non-PCM WAV subformat"
        );
    } else {
        ensure!(codec == 1, "expected PCM WAV");
    }
    let channels = le16(bytes, 2)?;
    let rate = le32(bytes, 4)?;
    let width = le16(bytes, 14)?.div_ceil(8);
    ensure!(channels > 0 && rate > 0 && width > 0, "invalid WAV format");
    Ok(Format {
        channels,
        width,
        rate,
    })
}

/// Seek to the data extent without copying PCM on duration-only queries.
fn scan(file: &mut fs::File) -> Result<(Format, usize)> {
    let mut header = [0u8; 12];
    file.read_exact(&mut header)?;
    ensure!(
        &header[..4] == b"RIFF" && &header[8..12] == b"WAVE",
        "not a PCM RIFF WAV"
    );
    let bound = u64::from(le32(&header, 4)?) + 8;
    ensure!(bound <= file.metadata()?.len(), "truncated RIFF WAV");
    let mut format = None;
    let mut offset = 12u64;
    while offset + 8 <= bound {
        let mut chunk = [0u8; 8];
        file.read_exact(&mut chunk)?;
        let length = u64::from(le32(&chunk, 4)?);
        let start = offset + 8;
        let end = start + length;
        ensure!(end <= bound, "truncated WAV chunk");
        if &chunk[..4] == b"fmt " {
            let mut bytes = vec![0u8; length.min(40) as usize];
            file.read_exact(&mut bytes)?;
            format = Some(parse_format(&bytes)?);
        } else if &chunk[..4] == b"data" {
            let format = format.context("WAV data before format")?;
            let frame_bytes = usize::from(format.channels) * usize::from(format.width);
            let complete = usize::try_from(length)? / frame_bytes * frame_bytes;
            return Ok((format, complete));
        }
        offset = end + length % 2;
        file.seek(SeekFrom::Start(offset))?;
    }
    anyhow::bail!("WAV data chunk missing")
}

pub fn read(path: &Path) -> Result<Wav> {
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let (format, length) = scan(&mut file)?;
    let mut data = Vec::new();
    data.try_reserve_exact(length)?;
    file.take(length as u64).read_to_end(&mut data)?;
    ensure!(data.len() == length, "truncated WAV data");
    Ok(Wav { format, data })
}

pub fn duration(path: &Path) -> Result<f64> {
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let (format, length) = scan(&mut file)?;
    let frame_bytes = usize::from(format.channels) * usize::from(format.width);
    Ok((length / frame_bytes) as f64 / f64::from(format.rate))
}

fn header(rate: u32, size: u32) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(44);
    bytes.extend(b"RIFF");
    bytes.extend(
        size.checked_add(36)
            .context("WAV exceeds RIFF size")?
            .to_le_bytes(),
    );
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(rate.to_le_bytes());
    bytes.extend(
        rate.checked_mul(2)
            .context("invalid sample rate")?
            .to_le_bytes(),
    );
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(size.to_le_bytes());
    Ok(bytes)
}

/// Match Python wave's mono PCM16 header and concatenate fixtures twice.
pub fn concatenate(paths: &[PathBuf], output: &Path, repeats: usize) -> Result<f64> {
    let mut rate = None;
    let mut data = Vec::new();
    for path in paths {
        let wav = read(path)?;
        ensure!(
            wav.format.channels == 1 && wav.format.width == 2,
            "long fixture requires mono PCM16"
        );
        ensure!(
            rate.is_none_or(|rate| rate == wav.format.rate),
            "fixture sample-rate mismatch"
        );
        rate = Some(wav.format.rate);
        data.extend(wav.data);
    }
    let rate = rate.unwrap_or(16000);
    let length = data
        .len()
        .checked_mul(repeats)
        .context("long WAV size overflow")?;
    let mut bytes = header(rate, u32::try_from(length)?)?;
    bytes.try_reserve(length)?;
    for _ in 0..repeats {
        bytes.extend(&data);
    }
    create_parent(output)?;
    fs::write(output, bytes)?;
    Ok(length as f64 / 2.0 / f64::from(rate))
}

/// Streaming PCM reader for bounded diagnostic windows.
pub struct PcmReader {
    file: fs::File,
    pub format: Format,
    data_offset: u64,
    pub frames: u64,
    frame_bytes: u64,
}

impl PcmReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = fs::File::open(path)?;
        let (format, length) = scan(&mut file)?;
        let frame_bytes = u64::from(format.channels) * u64::from(format.width);
        let data_offset = file.stream_position()?;
        Ok(Self {
            file,
            format,
            data_offset,
            frames: u64::try_from(length)? / frame_bytes,
            frame_bytes,
        })
    }

    pub fn read_frames(&mut self, start: u64, count: u64) -> Result<Vec<u8>> {
        ensure!(
            start
                .checked_add(count)
                .is_some_and(|end| end <= self.frames),
            "truncated source PCM"
        );
        let offset = self
            .data_offset
            .checked_add(
                start
                    .checked_mul(self.frame_bytes)
                    .context("PCM offset overflow")?,
            )
            .context("PCM offset overflow")?;
        let bytes = usize::try_from(
            count
                .checked_mul(self.frame_bytes)
                .context("PCM length overflow")?,
        )?;
        let mut result = vec![0; bytes];
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(&mut result)?;
        Ok(result)
    }
}

/// Write a new mono PCM16 fixture with the exact RIFF header.
pub fn write_mono_pcm16(path: &Path, rate: u32, pcm: &[u8]) -> Result<()> {
    use std::io::Write;
    ensure!(
        pcm.len().is_multiple_of(2),
        "expected complete PCM16 samples"
    );
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(&header(rate, u32::try_from(pcm.len())?)?)?;
    file.write_all(pcm)?;
    Ok(())
}
