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

// Only inspect rejected headers to distinguish a short length field from a
// complete length pointing beyond the packet. Opura owns all frame views.
fn take_length(data: &mut &[u8]) -> Result<usize> {
    let (length, tail) = match *data {
        [first @ 0..=251, tail @ ..] => (usize::from(*first), tail),
        [first, second, tail @ ..] => (usize::from(*first) + 4 * usize::from(*second), tail),
        _ => anyhow::bail!("Opus packet: truncated frame length"),
    };
    *data = tail;
    Ok(length)
}

// The exported InvalidAudio reason distinguishes errors that Opura groups together.
#[cold]
fn diagnose(packet: &[u8]) -> Result<()> {
    let (&toc, mut payload) = packet.split_first().context("Opus packet is empty")?;
    let count = match toc & 3 {
        1 => anyhow::bail!("Opus packet: code 1 payload is not evenly divisible"),
        2 => {
            take_length(&mut payload)?;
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
            claimed += take_length(&mut body)?;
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
    // A 255 byte contributes 254 padding bytes and continues the count.
    let run = payload[1..]
        .iter()
        .position(|&byte| byte != 255)
        .context("Opus packet: truncated padding count")?;
    let padding = run
        .saturating_mul(254)
        .saturating_add(usize::from(payload[1 + run]));
    let end = payload
        .len()
        .checked_sub(padding)
        .context("Opus packet: padding overruns packet")?;
    payload
        .get(2 + run..end)
        .context("Opus packet: padding overlaps the frame data")
}

#[cfg(test)]
mod tests;
