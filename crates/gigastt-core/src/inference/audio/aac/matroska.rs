//! Raw AAC access units from Matroska. Symphonia identifies the default audio
//! track, while Unlace verifies admitted container structure and Syom decodes AAC.
use anyhow::{Context, Result, bail, ensure};
use symphonia::core::io::MediaSourceStream;
use syom::{Decoder, Frame};
use unlace::demux::{DemuxEvent, Packet};

use super::super::pcm_source::ChannelSelect;
use super::super::{MAX_SAMPLE_RATE, audio_too_long_err, check_decode_abort, resolve_budget};
use super::{AacBlock, append_mono_planes, input::Reader, map_aac, stream_options};

mod admission;
#[cfg(test)]
mod tests;

const MAX_BLOCK_PCM_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn sniff(data: &[u8]) -> bool {
    data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3])
}

type SourceStream = MediaSourceStream<'static>;

struct Demux {
    track_id: u64,
    reader: Box<unlace::demux::Demuxer<SourceStream>>,
    tick_ns: i128,
    codec_delay_ns: u64,
    first_timestamp: Option<i128>,
}

pub(super) struct MatroskaSource {
    demux: Demux,
    decoder: Decoder,
    limit: Option<f64>,
    raw_frames: usize,
    rate: Option<u32>,
    channels: Option<usize>,
    delay_remaining: Option<usize>,
    finished: bool,
}

#[derive(Default)]
pub(super) struct NativeBlock {
    pub(super) rate: u32,
    pub(super) planes: Vec<Vec<f32>>,
}

impl NativeBlock {
    pub(super) fn len(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    fn push(&mut self, frame: Frame<'_>) -> syom::Result<()> {
        if self.planes.is_empty() {
            self.rate = frame.sample_rate;
            self.planes.resize_with(frame.planar.len(), Vec::new);
        }
        if self.rate != frame.sample_rate
            || self.planes.len() != frame.planar.len()
            || frame.planar.is_empty()
            || frame.planar.iter().any(|p| p.len() != frame.samples)
        {
            return Err(syom::AacError::decode("AAC native layout changed"));
        }
        let bytes = self
            .len()
            .checked_add(frame.samples)
            .and_then(|n| n.checked_mul(self.planes.len()))
            .and_then(|n| n.checked_mul(size_of::<f32>()));
        if !matches!(bytes, Some(n) if n <= MAX_BLOCK_PCM_BYTES) {
            return Err(syom::AacError::decode(
                "Matroska AAC decoded block exceeds memory budget",
            ));
        }
        for (dst, src) in self.planes.iter_mut().zip(frame.planar) {
            dst.extend_from_slice(src);
        }
        Ok(())
    }

    fn trim(&mut self, start: usize, end: usize) -> Result<()> {
        let len = self.len();
        ensure!(
            start <= len && end <= len - start,
            "Matroska AAC trim exceeds decoded block"
        );
        for plane in &mut self.planes {
            plane.truncate(len - end);
            plane.drain(..start);
        }
        Ok(())
    }

    pub(super) fn into_selected(self, channel: ChannelSelect) -> AacBlock {
        let frames = self.len();
        let channels = self.planes.len();
        let samples = match channel {
            ChannelSelect::One(index) => self.planes.into_iter().nth(index).unwrap_or_default(),
            ChannelSelect::Mono if channels == 1 => {
                self.planes.into_iter().next().unwrap_or_default()
            }
            ChannelSelect::Mono => {
                let mut samples = Vec::with_capacity(frames);
                let refs: Vec<&[f32]> = self.planes.iter().map(Vec::as_slice).collect();
                append_mono_planes(&mut samples, &refs);
                samples
            }
        };
        AacBlock {
            frames,
            samples,
            rate: self.rate,
            channels,
        }
    }
}

#[derive(Default)]
struct Lace {
    offset: u64,
    padding_ns: i64,
    stamp_ns: i128,
    index: u16,
}

impl Lace {
    fn accept(&mut self, packet: &Packet<'_>, track_id: u64) -> Result<()> {
        ensure!(
            packet.track_number == track_id,
            "Matroska AAC track mismatch"
        );
        if self.index == 0 {
            self.offset = packet.block_offset;
            self.padding_ns = packet.block_discard_padding_ns;
            self.stamp_ns = packet.block_timestamp_ns;
        }
        ensure!(
            self.offset == packet.block_offset
                && self.index == packet.lace_index
                && self.padding_ns == packet.block_discard_padding_ns,
            "Discontinuous Matroska AAC lace sequence"
        );
        Ok(())
    }
}

impl Demux {
    fn read_block(
        &mut self,
        decoder: &mut Decoder,
        raw_frames: usize,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Option<(NativeBlock, i64)>> {
        let mut block = NativeBlock::default();
        let mut lace = Lace::default();
        loop {
            check_decode_abort(abort)?;
            match self
                .reader
                .poll()
                .context("Invalid or truncated Matroska AAC audio")?
            {
                DemuxEvent::Packet(packet) => {
                    lace.accept(&packet, self.track_id)?;
                    decoder
                        .decode_au(packet.data, |frame| block.push(frame))
                        .map_err(map_aac)?;
                    lace.index += 1;
                    if lace.index == packet.lace_count {
                        self.check_timestamp(lace.stamp_ns, block.rate, raw_frames)?;
                        return Ok(Some((block, lace.padding_ns)));
                    }
                }
                DemuxEvent::Yield => {}
                DemuxEvent::NeedInput => bail!("Matroska AAC source would block"),
                DemuxEvent::TracksReady => bail!("Unexpected Matroska track change"),
                DemuxEvent::End(_) => {
                    ensure!(lace.index == 0, "Matroska ended within AAC laced block");
                    return Ok(None);
                }
            }
        }
    }

    fn check_timestamp(&mut self, stamp: i128, rate: u32, raw_frames: usize) -> Result<()> {
        let first = *self.first_timestamp.get_or_insert(stamp);
        let delta = stamp
            .checked_sub(first)
            .and_then(|d| d.checked_mul(i128::from(rate)))
            .and_then(|d| d.checked_sub(raw_frames as i128 * 1_000_000_000))
            .and_then(i128::checked_abs)
            .context("Matroska AAC timestamp overflow")?;
        ensure!(
            delta <= self.tick_ns * i128::from(rate),
            "Matroska AAC timeline gap or overlap"
        );
        Ok(())
    }
}

impl MatroskaSource {
    pub(super) fn open(input: Reader, limit: Option<f64>) -> Result<Option<Self>> {
        let Some((demux, asc)) = admission::open(input)? else {
            return Ok(None);
        };
        let decoder = Decoder::from_asc(&asc, stream_options(limit)).map_err(map_aac)?;
        Ok(Some(Self {
            demux,
            decoder,
            limit,
            raw_frames: 0,
            rate: None,
            channels: None,
            delay_remaining: None,
            finished: false,
        }))
    }

    fn consume_frame(&mut self, block: &NativeBlock) -> Result<()> {
        ensure!(
            block.rate > 0 && block.rate <= MAX_SAMPLE_RATE,
            "Unsupported sample rate: {}Hz",
            block.rate
        );
        ensure!(
            *self.rate.get_or_insert(block.rate) == block.rate
                && *self.channels.get_or_insert(block.planes.len()) == block.planes.len(),
            "Matroska AAC layout changed"
        );
        self.raw_frames = self
            .raw_frames
            .checked_add(block.len())
            .context("Matroska AAC frame count overflow")?;
        let (max, secs) = resolve_budget(self.limit, block.rate);
        if self.raw_frames > max {
            return Err(audio_too_long_err(self.raw_frames, block.rate, secs));
        }
        Ok(())
    }

    pub(super) fn next_block(
        &mut self,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Option<NativeBlock>> {
        check_decode_abort(abort)?;
        if self.finished {
            return Ok(None);
        }
        let Some((mut block, padding)) =
            self.demux
                .read_block(&mut self.decoder, self.raw_frames, abort)?
        else {
            return self.finish();
        };
        let delay = ns_to_samples(self.demux.codec_delay_ns, block.rate)?;
        let pad = ns_to_samples(padding.unsigned_abs(), block.rate)?;
        let skip = self.delay_remaining.get_or_insert(delay);
        let (start, end) = if padding < 0 { (pad, 0) } else { (0, pad) };
        ensure!(
            pad <= block.len(),
            "Matroska AAC discard padding exceeds block"
        );
        let priming = (*skip).min(block.len() - pad);
        *skip -= priming;
        self.consume_frame(&block)?;
        block.trim(start + priming, end)?;
        check_decode_abort(abort)?;
        // Even a fully trimmed block carries validated rate and layout.
        // Return it to the caller to bound opening and preserve abort polling.
        Ok(Some(block))
    }

    fn finish(&mut self) -> Result<Option<NativeBlock>> {
        self.finished = true;
        ensure!(
            self.delay_remaining.unwrap_or(0) == 0,
            "Matroska AAC codec delay exceeds decoded audio"
        );
        let mut tail = NativeBlock::default();
        self.decoder
            .finish(|frame| tail.push(frame))
            .map_err(map_aac)?;
        // Raw AAC access units are complete; finish may verify state but must
        // not invent PCM without corresponding packet timing.
        ensure!(tail.len() == 0, "Unexpected Matroska AAC decoder tail");
        Ok(None)
    }
}

fn ns_to_samples(value: u64, rate: u32) -> Result<usize> {
    let n = u128::from(value) * u128::from(rate);
    let frames = (n + 500_000_000) / 1_000_000_000;
    ensure!(
        n.abs_diff(frames * 1_000_000_000) < u128::from(rate),
        "Matroska AAC trim is not integral samples"
    );
    usize::try_from(frames).context("Matroska AAC trim overflow")
}
