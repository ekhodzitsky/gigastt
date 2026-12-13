//! PCM16 RIFF reader/writer. The canonical 44-byte output matches Python wave.
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub rate: u32,
    pub channels: u16,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            rate: 16_000,
            channels: 1,
        }
    }
}

impl Layout {
    pub fn frame_bytes(self) -> usize {
        self.channels as usize * 2
    }
}

pub struct Wav {
    pub layout: Layout,
    pub data: Vec<u8>,
}

impl Wav {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        ensure!(
            bytes.get(..4) == Some(b"RIFF") && bytes.get(8..12) == Some(b"WAVE"),
            "not a RIFF WAV: {}",
            path.display()
        );
        let size = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
        let end = size.checked_add(8).context("RIFF size")?;
        ensure!(end >= 12 && end <= bytes.len(), "truncated RIFF WAV");
        let (format, data) = chunks(&bytes[..end])?;
        let layout = parse_format(format)?;
        ensure!(
            data.len() % layout.frame_bytes() == 0,
            "incomplete WAV frame"
        );
        Ok(Self {
            layout,
            data: data.to_vec(),
        })
    }
    pub fn seconds(&self) -> f64 {
        self.data.len() as f64 / self.layout.frame_bytes() as f64 / self.layout.rate as f64
    }
}

fn chunks(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    let mut offset = 12;
    let mut format = None;
    while offset + 8 <= bytes.len() {
        let tag = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .context("chunk size")?,
        ) as usize;
        let start = offset + 8;
        let end = start.checked_add(size).context("chunk size")?;
        let data = bytes.get(start..end).context("truncated WAV chunk")?;
        if tag == b"fmt " {
            format = Some(data);
        }
        if tag == b"data" {
            return Ok((format.context("missing WAV format")?, data));
        }
        offset = end + size % 2;
    }
    anyhow::bail!("missing WAV data");
}

fn parse_format(bytes: &[u8]) -> Result<Layout> {
    ensure!(bytes.len() >= 16, "invalid WAV format");
    let encoding = u16::from_le_bytes(bytes[0..2].try_into()?);
    let channels = u16::from_le_bytes(bytes[2..4].try_into()?);
    let rate = u32::from_le_bytes(bytes[4..8].try_into()?);
    let bits = u16::from_le_bytes(bytes[14..16].try_into()?);
    let extensible_pcm = encoding == 0xfffe
        && bytes.get(24..40)
            == Some(&[
                1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
            ]);
    ensure!(
        (encoding == 1 || extensible_pcm) && bits == 16 && channels > 0 && rate > 0,
        "unexpected WAV format"
    );
    Ok(Layout { rate, channels })
}

pub fn pcm(path: &Path, layout: Layout) -> Result<Vec<u8>> {
    let wav = Wav::read(path)?;
    ensure!(
        wav.layout == layout,
        "unexpected WAV layout: {}",
        path.display()
    );
    Ok(wav.data)
}

fn header(data: &[u8], layout: Layout) -> Result<Vec<u8>> {
    let length = u32::try_from(data.len())?;
    ensure!(
        layout.rate > 0 && layout.channels > 0 && data.len().is_multiple_of(layout.frame_bytes()),
        "invalid WAV layout"
    );
    let frame_bytes = u16::try_from(layout.frame_bytes())?;
    let byte_rate = layout
        .rate
        .checked_mul(u32::from(frame_bytes))
        .context("byte rate")?;
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&length.checked_add(36).context("RIFF length")?.to_le_bytes());
    header.extend_from_slice(b"WAVEfmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&layout.channels.to_le_bytes());
    header.extend_from_slice(&layout.rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&frame_bytes.to_le_bytes());
    header.extend_from_slice(&16u16.to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&length.to_le_bytes());
    Ok(header)
}

pub fn write(path: &Path, data: &[u8], layout: Layout) -> Result<()> {
    use std::io::Write;
    let bytes = header(data, layout)?;
    let mut file = fs::File::create(path)?;
    file.write_all(&bytes)?;
    file.write_all(data)?;
    Ok(())
}

pub fn encode(data: &[u8], layout: Layout) -> Result<Vec<u8>> {
    let mut bytes = header(data, layout)?;
    bytes.extend_from_slice(data);
    Ok(bytes)
}
