//! AAC metadata and transport detection.
use super::{MAX_SAMPLE_RATE, map_aac, stream_options};
use anyhow::{Context, Result};
use std::io::{Read, Seek, SeekFrom};
use syom::{AacError, M4aSeek};

pub(crate) enum ProbeHit {
    FallThrough,
    Duration(Option<f64>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Transport {
    BareAdts,
    Streaming,
    SeekableM4a,
    Matroska,
}

/// Header duration for a buffer already in memory. Does not decode PCM.
pub(crate) fn probe_bytes(data: &[u8]) -> Result<ProbeHit> {
    if !sniff_slice(data) {
        return Ok(ProbeHit::FallThrough);
    }
    match syom::probe(data) {
        Ok(info) => Ok(ProbeHit::Duration(duration_of(
            info.meta.output_rate,
            info.duration,
        ))),
        Err(AacError::NotAac) => Ok(ProbeHit::FallThrough),
        Err(AacError::Format(_)) if syom::sniff_is_isobmff(data) => Ok(ProbeHit::FallThrough),
        Err(AacError::UnsupportedSampleRate { .. }) => Ok(ProbeHit::Duration(None)),
        Err(err) => Err(map_aac(err)).context("Unsupported audio format"),
    }
}

/// Duration for a file positioned at offset 0. M4A reads `moov` plus one
/// frame (for the presentation rate) and stops. ADTS and LATM have no
/// reliable header duration and return `Duration(None)` without a full read.
pub(crate) fn probe_file(mut file: std::fs::File) -> Result<ProbeHit> {
    if !sniff_file(&mut file).context("Failed to read audio file")? {
        return Ok(ProbeHit::FallThrough);
    }
    if !has_m4a_prefix(&mut file).context("Failed to read audio file")? {
        return Ok(ProbeHit::Duration(None));
    }
    let opts = stream_options(None);
    let mut seek = match M4aSeek::open(file, opts) {
        Ok(seek) => seek,
        Err(AacError::NotAac) => return Ok(ProbeHit::FallThrough),
        Err(AacError::UnsupportedSampleRate { .. } | AacError::Unsupported(_)) => {
            return Ok(ProbeHit::Duration(None));
        }
        Err(err) => return Err(map_aac(err)).context("Unsupported audio format"),
    };
    let samples = seek.presentation_len();
    let mut rate = None;
    let decoded = seek.decode(|frame| {
        rate = Some(frame.sample_rate);
        Err(AacError::decode("probe"))
    });
    match decoded {
        Ok(_) => {}
        Err(AacError::Decode(msg)) if msg == "probe" => {}
        Err(AacError::NotAac) => return Ok(ProbeHit::FallThrough),
        Err(err) => return Err(map_aac(err)).context("Unsupported audio format"),
    }
    Ok(ProbeHit::Duration(
        rate.and_then(|rate| seconds(rate, samples)),
    ))
}

/// Probe from the caller's current position and rewind before either decoder.
pub(super) fn has_m4a_prefix(reader: &mut (impl Read + Seek)) -> std::io::Result<bool> {
    let mut prefix = [0; 64];
    let n = reader.read(&mut prefix)?;
    reader.seek(SeekFrom::Start(0))?;
    Ok(syom::sniff_is_isobmff(&prefix[..n]))
}

fn seconds(rate: u32, samples: u64) -> Option<f64> {
    (rate > 0 && rate <= MAX_SAMPLE_RATE && samples > 0).then(|| samples as f64 / f64::from(rate))
}

fn duration_of(rate: u32, duration: syom::ProbeDuration) -> Option<f64> {
    match duration {
        syom::ProbeDuration::Exact { samples } | syom::ProbeDuration::Estimated { samples } => {
            seconds(rate, samples)
        }
        _ => None,
    }
}

/// AAC, including one leading ID3v2.3/2.4 tag in front of ADTS, LATM, or M4A.
///
/// syom's ADTS encoder writes an `iTunSMPB` tag, and [`syom::sniff_aac`] does
/// not look past it. The tag stays in the buffer: syom peels it while decoding
/// so the priming edit is not lost.
pub(super) fn sniff_slice(data: &[u8]) -> bool {
    classify_slice(data).is_some_and(|t| t != Transport::Matroska)
}

fn classify_prefix(data: &[u8]) -> Option<Transport> {
    if super::matroska::sniff(data) {
        Some(Transport::Matroska)
    } else if syom::sniff_is_isobmff(data) {
        Some(Transport::SeekableM4a)
    } else if syom::sniff_is_adts(data) {
        Some(Transport::BareAdts)
    } else {
        syom::sniff_is_latm(data).then_some(Transport::Streaming)
    }
}

pub(super) fn classify_slice(data: &[u8]) -> Option<Transport> {
    if let Some(transport) = classify_prefix(data) {
        return Some(transport);
    }
    match id3v2_payload_at(data) {
        Some(at) if at < data.len() && syom::sniff_aac(&data[at..]) => Some(Transport::Streaming),
        _ => None,
    }
}

/// File twin of [`sniff_slice`]. Rewinds to offset 0 either way. A tag that
/// runs past the first 64 bytes is sought to, not read in full.
pub(crate) fn sniff_file(file: &mut std::fs::File) -> std::io::Result<bool> {
    classify_file(file).map(|kind| kind.is_some_and(|t| t != Transport::Matroska))
}

pub(super) fn classify_file<R: Read + Seek>(file: &mut R) -> std::io::Result<Option<Transport>> {
    file.seek(SeekFrom::Start(0))?;
    let mut prefix = [0u8; 64];
    let n = file.read(&mut prefix)?;
    let prefix = &prefix[..n];
    let transport = if let Some(kind) = classify_prefix(prefix) {
        Some(kind)
    } else if let Some(at) = id3v2_payload_at(prefix) {
        let mut audio = [0u8; 16];
        let payload = if at < n {
            &prefix[at..]
        } else {
            file.seek(SeekFrom::Start(at as u64))?;
            let m = file.read(&mut audio)?;
            &audio[..m]
        };
        syom::sniff_aac(payload).then_some(Transport::Streaming)
    } else {
        None
    };
    file.seek(SeekFrom::Start(0))?;
    Ok(transport)
}

/// Offset of the bytes after one ID3v2.3/2.4 header. `None` when those
/// bytes are not that tag. A declared size above 1 GiB is refused.
fn id3v2_payload_at(data: &[u8]) -> Option<usize> {
    if data.len() < 10 || &data[..3] != b"ID3" {
        return None;
    }
    if data[3] != 3 && data[3] != 4 {
        return None;
    }
    if data[6..10].iter().any(|byte| byte & 0x80 != 0) {
        return None;
    }
    let body = (u32::from(data[6]) << 21)
        | (u32::from(data[7]) << 14)
        | (u32::from(data[8]) << 7)
        | u32::from(data[9]);
    let mut total = 10usize.saturating_add(body as usize);
    if data[5] & 0x10 != 0 {
        total = total.saturating_add(10);
    }
    if total > (1 << 30) {
        return None;
    }
    Some(total)
}

#[cfg(test)]
#[path = "probe/tests.rs"]
mod transport_tests;
