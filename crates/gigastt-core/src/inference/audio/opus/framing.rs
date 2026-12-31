//! Borrow Opura's frame views and preserve gigastt's malformed-packet diagnostics.

use anyhow::{Context as _, Result};

use super::OPUS_MAX_PACKET_SAMPLES;

/// Maximum frames in one Opus packet: 120 ms of 2.5 ms frames (RFC 6716 §3.2.5).
const OPUS_MAX_FRAMES: usize = 48;

/// Decoded samples per *frame* at 48 kHz for a TOC byte (RFC 6716 §3.1 and
/// Table 2): the 5-bit configuration selects the per-frame duration.
pub(crate) fn opus_samples_per_frame(toc: u8) -> usize {
    // SILK 10/20/40/60 ms, hybrid 10/20 ms, CELT 2.5/5/10/20 ms.
    #[rustfmt::skip]
    const FRAME_DURATION_48K: [usize; 32] = [
        480, 960, 1920, 2880, // SILK narrowband
        480, 960, 1920, 2880, // SILK mediumband
        480, 960, 1920, 2880, // SILK wideband
        480, 960,             // hybrid super-wideband
        480, 960,             // hybrid fullband
        120, 240, 480, 960,   // CELT narrowband
        120, 240, 480, 960,   // CELT wideband
        120, 240, 480, 960,   // CELT super-wideband
        120, 240, 480, 960,   // CELT fullband
    ];
    FRAME_DURATION_48K[(toc >> 3) as usize]
}

pub(super) fn split_opus_packet(packet: &[u8]) -> Result<opura::Packet<'_>> {
    match opura::Packet::parse(packet) {
        Ok(parsed) => Ok(parsed),
        Err(error) => {
            diagnose(packet)?;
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
    let mut frames = [&[][..]; OPUS_MAX_FRAMES];

    let count = match toc & 3 {
        0 => 1,
        1 => {
            if !payload.len().is_multiple_of(2) {
                anyhow::bail!("Opus packet: code 1 payload is not evenly divisible");
            }
            2
        }
        2 => {
            let (len, used) = opus_frame_len(payload)?;
            payload[used..]
                .split_at_checked(len)
                .context("Opus packet: code 2 first frame overruns packet")?;
            2
        }
        _ => split_code3(payload, &mut frames)?,
    };
    let samples = opus_samples_per_frame(toc) * count;
    anyhow::ensure!(
        samples <= OPUS_MAX_PACKET_SAMPLES,
        "Opus packet: {samples} samples exceeds 120 ms"
    );
    Ok(())
}

fn split_code3<'a>(payload: &'a [u8], frames: &mut [&'a [u8]]) -> Result<usize> {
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
    let mut lengths = [0usize; OPUS_MAX_FRAMES];
    let sizes = &mut lengths[..count];
    if flags & 0x80 != 0 {
        body = vbr_payload(body, sizes)?;
    } else {
        let remaining = body.len();
        if !remaining.is_multiple_of(count) {
            anyhow::bail!(
                "Opus packet: code 3 CBR payload of {remaining} does not divide into {count} frames"
            );
        }
        sizes.fill(remaining / count);
    }
    for (frame, &size) in frames.iter_mut().zip(sizes.iter()) {
        (*frame, body) = body
            .split_at_checked(size)
            .context("Opus packet: code 3 frame overruns packet")?;
    }
    anyhow::ensure!(
        body.is_empty(),
        "Opus packet: code 3 frames do not fill the packet"
    );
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

/// Every frame but the last carries its length. The last takes the remainder.
fn vbr_payload<'a>(mut body: &'a [u8], sizes: &mut [usize]) -> Result<&'a [u8]> {
    let last = sizes.len() - 1;
    let mut claimed = 0;
    for size in &mut sizes[..last] {
        let (len, used) = opus_frame_len(body)?;
        *size = len;
        claimed += len;
        body = &body[used..];
    }
    sizes[last] = body
        .len()
        .checked_sub(claimed)
        .context("Opus packet: code 3 frame lengths overrun packet")?;
    Ok(body)
}

#[cfg(test)]
mod tests;
