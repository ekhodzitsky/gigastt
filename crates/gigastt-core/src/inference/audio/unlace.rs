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
use unlace::demux::{AudioSelection, DemuxEvent, DemuxLimits, Demuxer};

use super::opus::OpusStream;
use super::pcm_source::ChannelSelect;
use super::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k, SampleRate};
use super::{audio_too_long_err, check_decode_abort, resolve_budget};

const RATE: u32 = 48_000;
const MAX_PACKET_FRAMES: usize = 5760;
const MAX_BLOCK_FRAMES: usize = 256 * MAX_PACKET_FRAMES;
const MAX_HEADER_BYTES: u64 = 8 * 1024 * 1024;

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
    channels: usize,
    track_number: u64,
    demux: Demuxer<Input>,
    decoder: OpusStream,
    block: Vec<f32>,
    pre_skip: usize,
    raw_frames: usize,
    max_frames: usize,
    limit_secs: f64,
    first_timestamp: Option<i128>,
    tick_ns: i128,
    ended: bool,
}

/// Only failure to identify the codec is eligible for generic re-identification.
#[derive(Debug, thiserror::Error)]
#[error("Cannot identify WebM audio codec")]
pub(super) struct CodecIdentificationError(#[source] symphonia::core::errors::Error);

/// If the bounded probe could not identify a codec, preserve the existing
/// non-Opus decoder only when the ordinary probe positively identifies a
/// different Matroska audio codec. Recognized Opus failures never reach here.
pub(super) fn require_non_opus_after_identification_error(
    format: &dyn symphonia::core::formats::FormatReader,
    error: Option<anyhow::Error>,
) -> Result<()> {
    use symphonia::core::{
        codecs::audio::{CODEC_ID_NULL_AUDIO, well_known::CODEC_ID_OPUS},
        formats::{TrackType, well_known::FORMAT_ID_MKV},
    };
    let selected = format
        .default_track(TrackType::Audio)
        .and_then(|track| track.codec_params.as_ref())
        .and_then(|params| params.audio())
        .map(|params| params.codec);
    let matroska = format.format_info().format == FORMAT_ID_MKV;
    if let Some(error) = error
        && (!matroska
            || selected.is_none_or(|codec| codec == CODEC_ID_OPUS || codec == CODEC_ID_NULL_AUDIO))
    {
        return Err(error);
    }
    // A generic probe must never admit Matroska Opus when the strict
    // probe did not select it, including a change in selected track.
    ensure!(
        !matroska || selected != Some(CODEC_ID_OPUS),
        "WebM Opus classification mismatch"
    );
    Ok(())
}

impl UnlaceSource {
    /// Probe without emitting PCM. Non-EBML/non-Opus callers may reopen their
    /// source for the legacy demuxer; recognized malformed input is an error.
    pub(super) fn probe<R: Read + Seek + Send + Sync + 'static>(
        input: R,
        max_audio_secs: Option<f64>,
    ) -> Result<Option<Self>> {
        Self::probe_with_budget(input, max_audio_secs, MAX_HEADER_BYTES)
    }

    fn probe_with_budget<R: Read + Seek + Send + Sync + 'static>(
        input: R,
        max_audio_secs: Option<f64>,
        header_bytes: u64,
    ) -> Result<Option<Self>> {
        use symphonia::core::{
            codecs::audio::well_known::CODEC_ID_OPUS,
            formats::{FormatOptions, TrackType, probe::Hint},
            io::MediaSourceStream,
            meta::MetadataOptions,
        };
        let bounded = Arc::new(AtomicBool::new(true));
        let mut input = ProbeInput {
            inner: input,
            remaining: header_bytes as usize,
            bounded: Arc::clone(&bounded),
        };
        let mut signature = [0; 4];
        let signature_result = input.read_exact(&mut signature);
        input.seek(SeekFrom::Start(0))?;
        if let Err(error) = signature_result {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(None);
            }
            return Err(error.into());
        }
        if signature != [0x1a, 0x45, 0xdf, 0xa3] {
            return Ok(None);
        }
        // Identify the codec using the existing permissive demuxer first.
        // Non-Opus files must not inherit unlace's narrower metadata admission.
        let format = symphonia::default::get_probe()
            .probe(
                &Hint::new(),
                MediaSourceStream::new(Box::new(input), Default::default()),
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(CodecIdentificationError)?;
        let Some(track) = format.default_track(TrackType::Audio) else {
            return Ok(None);
        };
        let Some(params) = track.codec_params.as_ref().and_then(|p| p.audio()) else {
            return Ok(None);
        };
        if params.codec != CODEC_ID_OPUS {
            return Ok(None);
        }
        let selected = u64::from(track.id);
        let selected_channels = params.channels.as_ref().map(|c| c.count()).unwrap_or(1);
        let mut input = format.into_inner();
        input.seek(SeekFrom::Start(0))?;
        let mut limits = DemuxLimits::default();
        limits.block.max_block_size = 1024 * 1024;
        limits.block.max_frame_size = 64 * 1024;
        limits.block.max_frames = 256;
        limits.framing.max_payload_size = 1024 * 1024;
        let mut demux = Demuxer::new(Box::new(input) as Input, AudioSelection::First, limits)?;
        loop {
            ensure!(
                demux.position() <= header_bytes,
                "WebM header exceeds probe budget"
            );
            match demux.poll().context("Invalid WebM header")? {
                DemuxEvent::TracksReady => {
                    ensure!(
                        demux.position() <= header_bytes,
                        "WebM header exceeds probe budget"
                    );
                    break;
                }
                DemuxEvent::Yield => {}
                DemuxEvent::NeedInput => bail!("WebM local source would block"),
                _ => bail!("WebM ended before audio track metadata"),
            }
        }
        let mut tracks = demux
            .tracks()
            .iter()
            .filter(|t| t.enabled && t.track_type == 2);
        let track = tracks.next().context("No enabled WebM audio track")?;
        ensure!(
            track.codec_id == "A_OPUS" && track.number == selected,
            "WebM audio track selection mismatch"
        );
        ensure!(
            tracks.next().is_none(),
            "Multiple enabled WebM audio tracks are unsupported"
        );
        let head = track.opus_head()?.context("Missing OpusHead")?;
        ensure!(
            head.mapping_family() == 0,
            "Unsupported Opus channel mapping"
        );
        ensure!(
            head.output_gain_q8_db() == 0,
            "Nonzero Opus output gain is unsupported"
        );
        let channels = usize::from(head.channels());
        ensure!(channels == selected_channels, "WebM audio channel mismatch");
        let decoder = OpusStream::new(channels, ChannelSelect::Mono)?;
        let pre_skip = usize::from(head.pre_skip_samples());
        let tick_ns = i128::from(
            demux
                .info()
                .context("Missing WebM timing metadata")?
                .timestamp_scale_ns,
        );
        let (max_frames, limit_secs) = resolve_budget(max_audio_secs, RATE);
        bounded.store(false, Ordering::Relaxed);
        Ok(Some(Self {
            channels,
            track_number: selected,
            demux,
            decoder,
            block: Vec::new(),
            pre_skip,
            raw_frames: 0,
            max_frames,
            limit_secs,
            first_timestamp: None,
            tick_ns,
            ended: false,
        }))
    }

    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    /// Lends one interleaved block after whole-block padding and stream pre-skip.
    /// Decoder scratch is bounded to 5760 interleaved stereo frames; retained
    /// interleaved block is bounded separately, independent of recording duration.
    pub(super) fn next_block(
        &mut self,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Option<&[f32]>> {
        check_decode_abort(abort)?;
        if self.ended {
            return Ok(None);
        }
        self.block.clear();
        let mut origin = None;
        let mut next_lace = 0;
        loop {
            check_decode_abort(abort)?;
            match self
                .demux
                .poll()
                .context("Invalid or truncated WebM audio")?
            {
                DemuxEvent::Packet(packet) => {
                    ensure!(
                        packet.track_number == self.track_number,
                        "WebM audio track selection mismatch"
                    );
                    if next_lace == 0 {
                        origin = Some(packet.block_offset);
                        let first = *self
                            .first_timestamp
                            .get_or_insert(packet.block_timestamp_ns);
                        let delta = packet
                            .block_timestamp_ns
                            .checked_sub(first)
                            .and_then(|n| n.checked_mul(i128::from(RATE)))
                            .and_then(|n| n.checked_sub(self.raw_frames as i128 * 1_000_000_000))
                            .and_then(i128::checked_abs)
                            .context("WebM timestamp arithmetic overflow")?;
                        ensure!(
                            delta <= self.tick_ns * i128::from(RATE),
                            "WebM audio timeline gap or overlap"
                        );
                    }
                    ensure!(
                        origin == Some(packet.block_offset) && packet.lace_index == next_lace,
                        "Discontinuous WebM lace sequence"
                    );
                    ensure!(
                        self.block.len() / self.channels <= MAX_BLOCK_FRAMES - MAX_PACKET_FRAMES,
                        "Decoded WebM block exceeds budget"
                    );
                    let before = self.block.len();
                    let expected_frames = OpusStream::packet_frames(packet.data)?;
                    let decoded = self.decoder.decode_interleaved_packet(packet.data)?;
                    let frames = decoded.len() / self.channels;
                    self.block.extend_from_slice(decoded);
                    ensure!(
                        frames == expected_frames
                            && frames <= MAX_PACKET_FRAMES
                            && self.block.len() - before == frames * self.channels,
                        "Invalid Opus decoded packet duration"
                    );
                    self.raw_frames = self
                        .raw_frames
                        .checked_add(frames)
                        .context("Opus duration overflow")?;
                    if self.raw_frames > self.max_frames {
                        return Err(audio_too_long_err(self.raw_frames, RATE, self.limit_secs));
                    }
                    next_lace += 1;
                    check_decode_abort(abort)?;
                    if next_lace == packet.lace_count {
                        trim_block(
                            &mut self.block,
                            self.channels,
                            packet.block_discard_padding_ns,
                            &mut self.pre_skip,
                        )?;
                        return Ok(Some(&self.block));
                    }
                }
                DemuxEvent::End(_) => {
                    ensure!(next_lace == 0, "WebM ended within a laced block");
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

    pub(super) fn drain_channels(
        mut self,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<Vec<f32>>> {
        #[cfg(test)]
        super::opus::CHANNEL_DECODE_PASSES.with(|count| count.set(count.get() + 1));
        let channels = self.channels;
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
