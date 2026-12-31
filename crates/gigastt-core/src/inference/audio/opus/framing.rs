//! Borrow Opura's frame views and preserve gigastt's malformed-packet diagnostics.

use anyhow::{Context as _, Result};

use super::OPUS_MAX_PACKET_SAMPLES;

/// Maximum frames in one Opus packet: 120 ms of 2.5 ms frames (RFC 6716 §3.2.5).
const OPUS_MAX_FRAMES: usize = 48;

pub(super) fn split_opus_packet(packet: &[u8]) -> Result<opura::Packet<'_>> {
    match opura::Packet::parse(packet) {
        Ok(parsed) => Ok(parsed),
        Err(error) => {
            if error != opura::PacketError::FrameTooLarge {
                diagnose(packet)?;
            }
            anyhow::bail!(
                "Opus decode error: {}",
                opura::decoder::DecoderError::Framing(error)
            )
        }
    }
}

/// A frame length as written on the wire (RFC 6716 §3.2.1): one byte below
/// 252, otherwise two bytes encoding `second * 4 + first`. Returns the length
/// and how many bytes it occupied.
fn opus_frame_len(data: &[u8]) -> Result<(usize, usize)> {
    let first = usize::from(
        *data
            .first()
            .context("Opus packet: truncated frame length")?,
    );
    if first < 252 {
        return Ok((first, 1));
    }
    let second = usize::from(*data.get(1).context("Opus packet: truncated frame length")?);
    Ok((second * 4 + first, 2))
}

/// The padding length of a code 3 packet (RFC 6716 §3.2.5): a run of bytes
/// where 255 contributes 254 and continues, and any other value terminates.
/// Returns the padding size and how many bytes the count itself occupied.
fn opus_padding_len(data: &[u8]) -> Result<(usize, usize)> {
    let mut padding = 0usize;
    let mut used = 0usize;
    loop {
        let byte = usize::from(
            *data
                .get(used)
                .context("Opus packet: truncated padding count")?,
        );
        used += 1;
        if byte == 255 {
            padding += 254;
        } else {
            padding += byte;
            return Ok((padding, used));
        }
    }
}

// The exported InvalidAudio reason distinguishes errors that Opura groups together.
#[cold]
fn diagnose(packet: &[u8]) -> Result<()> {
    let (&toc, payload) = packet.split_first().context("Opus packet is empty")?;
    let count = match toc & 3 {
        1 => anyhow::bail!("Opus packet: code 1 payload is not evenly divisible"),
        2 => {
            opus_frame_len(payload)?;
            anyhow::bail!("Opus packet: code 2 first frame overruns packet");
        }
        3 => check_code3_header(payload)?,
        _ => return Ok(()),
    };
    // A TOC-only packet gives the duration of a single frame, including DTX.
    let samples = usize::from(opura::Packet::parse(&[toc & 0xfc])?.frame_samples()) * count;
    anyhow::ensure!(
        samples <= OPUS_MAX_PACKET_SAMPLES,
        "Opus packet: {samples} samples exceeds 120 ms"
    );
    Ok(())
}

fn check_code3_header(payload: &[u8]) -> Result<usize> {
    let (&flags, mut body) = payload
        .split_first()
        .context("Opus packet: code 3 is missing its frame count")?;
    let count = usize::from(flags & 0x3F);
    if !(1..=OPUS_MAX_FRAMES).contains(&count) {
        anyhow::bail!("Opus packet: code 3 frame count {count} out of range");
    }
    if flags & 0x40 != 0 {
        body = unpadded_body(payload)?;
    }
    if flags & 0x80 != 0 {
        let mut claimed = 0;
        for _ in 1..count {
            let (length, used) = opus_frame_len(body)?;
            claimed += length;
            body = &body[used..];
        }
        anyhow::ensure!(
            claimed <= body.len(),
            "Opus packet: code 3 frame lengths overrun packet"
        );
    } else {
        let remaining = body.len();
        if !remaining.is_multiple_of(count) {
            anyhow::bail!(
                "Opus packet: code 3 CBR payload of {remaining} does not divide into {count} frames"
            );
        }
    }
    Ok(count)
}

fn unpadded_body(payload: &[u8]) -> Result<&[u8]> {
    let (padding, used) = opus_padding_len(&payload[1..])?;
    let end = payload
        .len()
        .checked_sub(padding)
        .context("Opus packet: padding overruns packet")?;
    payload
        .get(1 + used..end)
        .context("Opus packet: padding overlaps the frame data")
}

#[cfg(test)]
mod tests;
