//! Bounded sequential WebM/Matroska Opus source.
//!
//! This strict path deliberately applies container trim metadata that the
//! legacy path ignores. It is not a transparent decoder replacement.
use std::io::{Read, Seek, SeekFrom};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
#[cfg(test)]
use unlace::demux::{AudioSelection, DemuxLimits};
use unlace::demux::{DemuxEvent, Demuxer, Packet};

use super::input::Abort;
use super::opus::{
    OPUS_DECODE_RATE as RATE, OPUS_MAX_PACKET_SAMPLES as MAX_PACKET_FRAMES, OpusStream,
};
#[cfg(test)]
use super::pcm_source::ChannelSelect;
use super::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k, SampleRate};
use super::{audio_too_long_err, check_decode_abort};

mod admission;
pub(super) use admission::{CodecIdentificationError, require_non_opus_after_identification_error};

const MAX_LACES: usize = 256;
const MAX_BLOCK_FRAMES: usize = MAX_LACES * MAX_PACKET_FRAMES;

type Input = Box<dyn Read + Send + Sync>;

// Both codec identification and strict header parsing share this physical-read
// budget. Once TracksReady is validated, normal sequential reads are enabled.
struct ProbeInput<R> {
    inner: R,
    remaining: usize,
    bounded: Arc<AtomicBool>,
}

impl<R: Read> Read for ProbeInput<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if !self.bounded.load(Ordering::Relaxed) {
            return self.inner.read(buf);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            return Err(std::io::Error::other("WebM probe read budget exceeded"));
        }
        let limit = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..limit])?;
        self.remaining -= n;
        Ok(n)
    }
}

impl<R: Seek> Seek for ProbeInput<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl<R: Read + Seek + Send + Sync> symphonia::core::io::MediaSource for ProbeInput<R> {
    fn is_seekable(&self) -> bool {
        // Preserve legacy codec identification, including bounded lookups of
        // existing SeekHead metadata. The format and its metadata are dropped
        // before sequential strict Opus decoding starts.
        true
    }
    fn byte_len(&self) -> Option<u64> {
        None
    }
}

pub(super) struct UnlaceSource {
    demux: Demuxer<Input>,
    audio: Audio,
    block: Vec<f32>,
    pre_skip: usize,
    ended: bool,
}

struct Audio {
    channels: usize,
    track_number: u64,
    decoder: OpusStream,
    raw_frames: usize,
    max_frames: usize,
    limit_secs: f64,
    first_timestamp: Option<i128>,
    tick_ns: i128,
}

#[derive(Default)]
struct Laces {
    origin: u64,
    next: u16,
}

impl Audio {
    fn check_timestamp(&mut self, timestamp: i128) -> Result<()> {
        let first = *self.first_timestamp.get_or_insert(timestamp);
        let delta = timestamp
            .checked_sub(first)
            .and_then(|n| n.checked_mul(i128::from(RATE)))
            .and_then(|n| n.checked_sub(self.raw_frames as i128 * 1_000_000_000))
            .and_then(i128::checked_abs)
            .context("WebM timestamp arithmetic overflow")?;
        ensure!(
            delta <= self.tick_ns * i128::from(RATE),
            "WebM audio timeline gap or overlap"
        );
        Ok(())
    }

    fn append(
        &mut self,
        packet: &Packet<'_>,
        laces: &mut Laces,
        block: &mut Vec<f32>,
    ) -> Result<()> {
        ensure!(
            packet.track_number == self.track_number,
            "WebM audio track selection mismatch"
        );
        if laces.next == 0 {
            laces.origin = packet.block_offset;
            self.check_timestamp(packet.block_timestamp_ns)?;
        }
        ensure!(
            laces.origin == packet.block_offset && packet.lace_index == laces.next,
            "Discontinuous WebM lace sequence"
        );
        self.decode(packet.data, block)?;
        laces.next += 1;
        Ok(())
    }

    fn decode(&mut self, data: &[u8], block: &mut Vec<f32>) -> Result<()> {
        ensure!(
            block.len() / self.channels <= MAX_BLOCK_FRAMES - MAX_PACKET_FRAMES,
            "Decoded WebM block exceeds budget"
        );
        let (expected_frames, decoded) = self.decoder.decode_interleaved_packet(data)?;
        let frames = decoded.len() / self.channels;
        block.extend_from_slice(decoded);
        ensure!(
            frames == expected_frames
                && frames <= MAX_PACKET_FRAMES
                && decoded.len() == frames * self.channels,
            "Invalid Opus decoded packet duration"
        );
        self.raw_frames = self
            .raw_frames
            .checked_add(frames)
            .context("Opus duration overflow")?;
        if self.raw_frames > self.max_frames {
            return Err(audio_too_long_err(self.raw_frames, RATE, self.limit_secs));
        }
        Ok(())
    }
}

impl UnlaceSource {
    pub(super) fn channels(&self) -> usize {
        self.audio.channels
    }

    /// Lends one interleaved block after whole-block padding and stream pre-skip.
    pub(super) fn next_block(&mut self, abort: Abort<'_>) -> Result<Option<&[f32]>> {
        check_decode_abort(abort)?;
        if self.ended {
            return Ok(None);
        }
        self.block.clear();
        let mut laces = Laces::default();
        loop {
            check_decode_abort(abort)?;
            let event = self
                .demux
                .poll()
                .context("Invalid or truncated WebM audio")?;
            match event {
                DemuxEvent::Packet(packet) => {
                    self.audio.append(&packet, &mut laces, &mut self.block)?;
                    check_decode_abort(abort)?;
                    if laces.next == packet.lace_count {
                        trim_block(
                            &mut self.block,
                            self.audio.channels,
                            packet.block_discard_padding_ns,
                            &mut self.pre_skip,
                        )?;
                        return Ok(Some(&self.block));
                    }
                }
                DemuxEvent::End(_) => {
                    ensure!(laces.next == 0, "WebM ended within a laced block");
                    ensure!(self.pre_skip == 0, "Opus pre-skip exceeds decoded audio");
                    self.ended = true;
                    return Ok(None);
                }
                DemuxEvent::Yield => {}
                DemuxEvent::NeedInput => bail!("WebM local source would block"),
                DemuxEvent::TracksReady => bail!("Repeated WebM track metadata"),
            }
        }
    }

    pub(super) fn drain_channels(mut self, abort: Abort<'_>) -> Result<Vec<Vec<f32>>> {
        #[cfg(test)]
        super::opus::CHANNEL_DECODE_PASSES.with(|count| count.set(count.get() + 1));
        let channels = self.audio.channels;
        let mut accumulators: Vec<_> = (0..channels)
            .map(|_| ResampleTo16k::new(SampleRate(RATE), None))
            .collect();
        while let Some(block) = self.next_block(abort)? {
            for frame in block.chunks_exact(channels) {
                for (acc, &sample) in accumulators.iter_mut().zip(frame) {
                    acc.stage().push(sample);
                    if acc.stage().len() == RESAMPLE_STAGING_FRAMES {
                        check_decode_abort(abort)?;
                        acc.flush_full()?;
                    }
                }
            }
        }
        check_decode_abort(abort)?;
        accumulators
            .into_iter()
            .map(ResampleTo16k::finish)
            .collect()
    }
}

fn trim_block(
    pcm: &mut Vec<f32>,
    channels: usize,
    padding_ns: i64,
    pre_skip: &mut usize,
) -> Result<()> {
    let numerator = i128::from(padding_ns).abs() * i128::from(RATE);
    let frames = (numerator + 500_000_000) / 1_000_000_000;
    ensure!(
        (numerator - frames * 1_000_000_000).abs() < i128::from(RATE),
        "Opus discard padding is not an integral sample count"
    );
    let frames = usize::try_from(frames).context("Opus padding overflow")?;
    ensure!(
        frames <= pcm.len() / channels,
        "Opus padding exceeds decoded block"
    );
    if padding_ns < 0 {
        pcm.drain(..frames * channels);
    } else {
        pcm.truncate(pcm.len() - frames * channels);
    }
    let skip = (*pre_skip).min(pcm.len() / channels);
    pcm.drain(..skip * channels);
    *pre_skip -= skip;
    Ok(())
}

#[cfg(test)]
mod tests;
