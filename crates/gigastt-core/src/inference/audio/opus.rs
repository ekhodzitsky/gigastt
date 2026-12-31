//! Ogg/Opus packet decode and soft-EOF demux helpers.
#![cfg(feature = "file-decode")]

use anyhow::Result;
use symphonia::core::formats::FormatReader;

use super::audio_too_long_err;
use super::pcm_source::ChannelSelect;

/// Opus always decodes at 48 kHz regardless of the container's declared input
/// rate (RFC 7845 §5.1), so this — not the header rate — is the unit the length
/// budget counts and a duration trip reports.
pub(super) const OPUS_DECODE_RATE: u32 = 48_000;
/// Maximum per-channel samples in 120 ms at 48 kHz (RFC 6716 §3.2.5).
pub(super) const OPUS_MAX_PACKET_SAMPLES: usize = 5760;

/// True when a demuxer `next_packet` failure is a recoverable end-of-stream.
///
/// Symphonia surfaces a missing Ogg EOS page as `IoError(UnexpectedEof)` rather
/// than `Ok(None)`. Real-world producers (notably Android Telegram voice notes)
/// often omit EOS; if any PCM has already been decoded, treat that EOF as a
/// clean stream end so the upload still transcribes (see issue #217).
pub(crate) fn is_recoverable_packet_eof(err: &symphonia::core::errors::Error) -> bool {
    matches!(
        err,
        symphonia::core::errors::Error::IoError(ioe)
            if ioe.kind() == std::io::ErrorKind::UnexpectedEof
    )
}

/// Pull the next demux packet, treating UnexpectedEof after successful PCM as EOS.
///
/// Returns `Ok(Some(packet))` to decode, `Ok(None)` to end the loop, or `Err`
/// for non-recoverable demux failures (and EOF with no audio yet).
pub(super) fn next_demux_packet(
    format: &mut dyn FormatReader,
    have_pcm: bool,
) -> Result<Option<symphonia::core::packet::Packet>> {
    match format.next_packet() {
        Ok(Some(p)) => Ok(Some(p)),
        Ok(None) => Ok(None),
        Err(e) if is_recoverable_packet_eof(&e) && have_pcm => {
            tracing::debug!(
                "Demux UnexpectedEof after PCM already decoded; treating as end of stream"
            );
            Ok(None)
        }
        Err(e) => Err(anyhow::anyhow!("Error reading packet: {e}")),
    }
}

mod opura_decoder;
use opura_decoder::{FrameDecoder, new_opus_decoder};

/// Packet-at-a-time Opus decode, mixed down to mono as it goes.
///
/// The streaming counterpart of [`decode_opus_channels`], which has to hold
/// every channel of the whole file before anything can be mixed or resampled —
/// the reason the Opus path stayed on the whole-buffer duration ceiling while
/// every other container streamed. This one holds a single packet.
///
/// The mix is the same mean
/// [`mix_channels_to_mono`](super::decode::mix_channels_to_mono) computes, in
/// the same summation order, so the samples are identical rather than merely
/// equivalent.
pub(super) struct OpusStream {
    decoder: FrameDecoder,
    channels: usize,
    /// Mix down, or keep one channel — `channels=split` needs the latter, and
    /// without it a per-channel read of an `.opus` would silently get the mix.
    channel: ChannelSelect,
    /// Interleaved per-packet scratch, hoisted out of the decode loop.
    pcm: Vec<f32>,
    /// Per-frame code 0 packet scratch, hoisted out of the decode loop.
    frame: Vec<u8>,
}

impl OpusStream {
    pub(super) fn new(channels: usize, channel: ChannelSelect) -> Result<Self> {
        Ok(Self {
            decoder: new_opus_decoder(channels)?,
            channels,
            channel,
            pcm: Vec::new(),
            frame: Vec::new(),
        })
    }

    /// Return the declared frame count alongside the PCM so strict WebM
    /// validation can compare the two without parsing the packet again.
    pub(super) fn decode_interleaved_packet(&mut self, data: &[u8]) -> Result<(usize, &[f32])> {
        let framing = framing::parse(data, |prefix| {
            let frames = prefix.frames();
            self.decode_frames(data[0], prefix, &frames[..frames.len() - 1])?;
            Ok(())
        })?;
        let decoded = self.decode_frames(data[0], &framing, framing.frames())?;
        Ok((
            usize::from(framing.duration_samples()),
            &self.pcm[..decoded],
        ))
    }

    fn decode_frames(
        &mut self,
        toc: u8,
        framing: &opura::Packet<'_>,
        frames: &[&[u8]],
    ) -> Result<usize> {
        let frame_size = usize::from(framing.frame_samples());
        let samples = usize::from(framing.duration_samples());
        self.pcm.resize(samples * self.channels, 0.0);
        let mut decoded = 0;
        for frame in frames {
            self.frame.clear();
            self.frame.reserve(frame.len() + 1);
            // Preserve the configuration, changing only the TOC to single-frame code 0.
            self.frame.push(toc & 0xFC);
            self.frame.extend_from_slice(frame);
            let written = self
                .decoder
                .decode(&self.frame, frame_size, &mut self.pcm[decoded..])
                .map_err(|e| anyhow::anyhow!("Opus decode error: {e}"))?;
            decoded += written.min(frame_size) * self.channels;
        }
        Ok(decoded)
    }

    /// Append the mono mix or a selected channel and report the decoded frame count.
    pub(super) fn decode_packet(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<usize> {
        let channels = self.channels;
        let channel = self.channel;
        let (_, pcm) = self.decode_interleaved_packet(data)?;
        append_channel(pcm, channels, channel, out);
        Ok(pcm.len() / channels)
    }
}

/// Apply the same channel selection to individual packets and trimmed WebM blocks.
pub(super) fn append_channel(
    pcm: &[f32],
    channels: usize,
    channel: ChannelSelect,
    out: &mut Vec<f32>,
) {
    match channel {
        ChannelSelect::Mono => push_mono_mix(pcm, channels, pcm.len() / channels, out),
        ChannelSelect::One(k) if k < channels => {
            out.extend(pcm.chunks_exact(channels).map(|frame| frame[k]))
        }
        ChannelSelect::One(_) => {}
    }
}

/// Append the mono mix of the first `frames` interleaved frames of `pcm`.
///
/// Deliberately the same arithmetic as
/// [`mix_channels_to_mono`](super::decode::mix_channels_to_mono) over the same
/// samples de-interleaved — same summation order, same divisor — so mixing
/// per packet cannot drift from mixing the whole file at once. Pinned against
/// it in `tests.rs`.
pub(super) fn push_mono_mix(pcm: &[f32], channels: usize, frames: usize, out: &mut Vec<f32>) {
    let ch = channels as f32;
    for frame in 0..frames {
        let base = frame * channels;
        out.push(pcm[base..base + channels].iter().sum::<f32>() / ch);
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static CHANNEL_DECODE_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct OpusTrack {
    pub(super) id: u32,
    pub(super) channels: usize,
}

/// Keep every decoded plane at 48 kHz. The budget counts samples per channel.
pub(super) fn decode_opus_channels(
    format: &mut dyn FormatReader,
    track: OpusTrack,
    (max_samples, limit_secs): (usize, f64),
    abort: super::input::Abort<'_>,
) -> Result<Vec<Vec<f32>>> {
    super::check_decode_abort(abort)?;
    #[cfg(test)]
    CHANNEL_DECODE_PASSES.with(|count| count.set(count.get() + 1));
    let channels = track.channels;
    let mut stream = OpusStream::new(channels, ChannelSelect::Mono)?;
    let mut planes = vec![Vec::new(); channels];
    loop {
        super::check_decode_abort(abort)?;
        let Some(packet) = next_demux_packet(format, !planes[0].is_empty())? else {
            break;
        };
        if packet.track_id != track.id {
            continue;
        }
        let (_, pcm) = stream.decode_interleaved_packet(&packet.data)?;
        super::check_decode_abort(abort)?;
        append_planes(&mut planes, pcm);
        if planes[0].len() > max_samples {
            return Err(audio_too_long_err(
                planes[0].len(),
                OPUS_DECODE_RATE,
                limit_secs,
            ));
        }
    }
    super::check_decode_abort(abort)?;
    Ok(planes)
}

fn append_planes(planes: &mut [Vec<f32>], pcm: &[f32]) {
    if let [mono] = planes {
        mono.extend_from_slice(pcm);
        return;
    }
    for frame in pcm.chunks_exact(planes.len()) {
        for (plane, &sample) in planes.iter_mut().zip(frame) {
            plane.push(sample);
        }
    }
}

mod framing;
