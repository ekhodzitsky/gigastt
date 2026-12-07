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
mod tests {
    use super::*;
    #[test]
    fn signed_padding_spans_laces_before_stream_pre_skip() {
        let mut positive = (0..2880).map(|x| x as f32).collect::<Vec<_>>();
        let mut skip = 312;
        trim_block(&mut positive, 1, 30_000_000, &mut skip).unwrap();
        assert_eq!(positive, (312..1440).map(|x| x as f32).collect::<Vec<_>>());
        let mut negative = (0..2880).map(|x| x as f32).collect::<Vec<_>>();
        let mut skip = 312;
        trim_block(&mut negative, 1, -30_000_000, &mut skip).unwrap();
        assert_eq!(negative, (1752..2880).map(|x| x as f32).collect::<Vec<_>>());
    }
    #[test]
    fn pre_skip_carries_across_blocks_and_impossible_padding_fails() {
        let mut skip = 1200;
        let mut first = vec![1.0; 960];
        trim_block(&mut first, 1, 0, &mut skip).unwrap();
        assert!(first.is_empty());
        assert_eq!(skip, 240);
        let mut second = vec![2.0; 960];
        trim_block(&mut second, 1, 0, &mut skip).unwrap();
        assert_eq!(second.len(), 720);
        assert_eq!(skip, 0);
        assert!(trim_block(&mut second, 1, 1_000_000_000, &mut skip).is_err());
        assert!(trim_block(&mut second, 1, 1, &mut skip).is_err());
    }
    fn element(id: u32, bytes: &[u8]) -> Vec<u8> {
        let ib = id.to_be_bytes();
        let start = ib.iter().position(|b| *b != 0).unwrap();
        let mut out = ib[start..].to_vec();
        let width = (1..=8)
            .find(|n| bytes.len() < ((1usize << (7 * n)) - 1))
            .unwrap();
        let size = (bytes.len() as u64 | (1u64 << (7 * width))).to_be_bytes();
        out.extend_from_slice(&size[8 - width..]);
        out.extend_from_slice(bytes);
        out
    }
    fn num(id: u32, value: u64) -> Vec<u8> {
        element(id, &value.to_be_bytes())
    }
    fn document(blocks: usize, padding: i64, skip: u16, stereo: bool) -> Vec<u8> {
        document_with_tracks(blocks, padding, skip, stereo, None)
    }

    fn document_with_tracks(
        blocks: usize,
        padding: i64,
        skip: u16,
        stereo: bool,
        second_default: Option<bool>,
    ) -> Vec<u8> {
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, if stereo { 2 } else { 1 }]);
        head.extend_from_slice(&skip.to_le_bytes());
        head.extend_from_slice(&48000u32.to_le_bytes());
        head.extend_from_slice(&[0, 0, 0]);
        let make_track = |number: u64, default: bool| {
            let mut track = num(0xd7, number);
            track.extend(num(0x73c5, number));
            track.extend(num(0x88, u64::from(default)));
            track.extend(num(0x83, 2));
            track.extend(element(0x86, b"A_OPUS"));
            track.extend(element(0x63a2, &head));
            track.extend(num(0x56aa, u64::from(skip) * 1_000_000_000 / 48000));
            track.extend(num(0x56bb, 80_000_000));
            let mut audio = element(0xb5, &48000f64.to_be_bytes());
            audio.extend(num(0x9f, if stereo { 2 } else { 1 }));
            track.extend(element(0xe1, &audio));
            element(0xae, &track)
        };
        let mut tracks = make_track(1, !second_default.unwrap_or(false));
        if let Some(default) = second_default {
            tracks.extend(make_track(2, default));
        }
        let mut info = num(0x2ad7b1, 1_000_000);
        info.extend(element(0x4d80, b"gigastt tests"));
        info.extend(element(0x5741, b"synthetic fixture"));
        let mut segment = element(0x1549a966, &info);
        segment.extend(element(0x1654ae6b, &tracks));
        for index in 0..blocks {
            let mut cluster = num(0xe7, (index * 60) as u64);
            let mut block = vec![0x81, 0, 0, 4, 2]; // fixed lacing, three 20ms silence packets
            block.extend_from_slice(&[0xf8, 0xff, 0xfe, 0xf8, 0xff, 0xfe, 0xf8, 0xff, 0xfe]);
            let mut group = element(0xa1, &block);
            group.extend(num(0x9b, 60));
            group.extend(element(0x75a2, &padding.to_be_bytes()));
            cluster.extend(element(0xa0, &group));
            segment.extend(element(0x1f43b675, &cluster));
        }
        let mut ebml = element(0x4282, b"webm");
        ebml.extend(num(0x4287, 4));
        ebml.extend(num(0x4285, 2));
        let mut out = element(0x1a45dfa3, &ebml);
        out.extend(element(0x18538067, &segment));
        out
    }

    #[test]
    fn native_filewindows_laced_trim_window_tail_and_channels() {
        use super::super::decode::decode_audio_bytes_shared;
        use super::super::stream::{FileWindows, PcmWindows, WindowSpec};
        use bytes::Bytes;
        for stereo in [false, true] {
            for padding in [30_000_000, -30_000_000, 0] {
                let data = Bytes::from(document(40, padding, 312, stereo));
                let full = decode_audio_bytes_shared(data.clone()).unwrap();
                let expected_48k =
                    40 * (2880 - (padding.unsigned_abs() as usize * 48000 / 1_000_000_000)) - 312;
                assert!((full.len() as isize - (expected_48k / 3) as isize).abs() <= 2);
                let spec = WindowSpec::new(4000, 4000, 1280);
                let mut windows = FileWindows::from_bytes(data, spec, None).unwrap();
                let mut count = 0;
                while let Some(window) = windows.next_window().unwrap() {
                    assert_eq!(
                        window.samples,
                        &full[window.start_sample..window.start_sample + window.samples.len()]
                    );
                    assert!(window.samples.len() <= 4000);
                    count += 1;
                }
                assert!(count > 1);
                assert_eq!(windows.total_16k_samples(), full.len());
            }
        }
    }
    #[test]
    fn native_filewindows_budget_abort_and_truncated_tail_fail() {
        use super::super::pcm_source::PcmSource;
        use bytes::Bytes;
        let data = Bytes::from(document(50, 0, 312, false));
        let open = || PcmSource::from_bytes(data.clone(), None, ChannelSelect::Mono).unwrap();
        let bounded = PcmSource::from_bytes(data.clone(), Some(0.1), ChannelSelect::Mono).unwrap();
        assert!(bounded.drain_to_vec(None).is_err());
        assert!(open().drain_to_vec(Some(&|| true)).is_err());
        let polls = std::sync::atomic::AtomicUsize::new(0);
        let abort = || polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 8;
        assert!(open().drain_to_vec(Some(&abort)).is_err());
        assert!(polls.load(std::sync::atomic::Ordering::Relaxed) >= 8);
        let truncated = data.slice(..data.len() - 1);
        assert!(
            PcmSource::from_bytes(truncated, None, ChannelSelect::Mono)
                .unwrap()
                .drain_to_vec(None)
                .is_err()
        );
    }

    #[test]
    fn source_has_duration_independent_retention_and_midstream_abort() {
        use std::io::Cursor;
        let mut source = UnlaceSource::probe(Cursor::new(document(2000, 0, 312, false)), None)
            .unwrap()
            .unwrap();
        let mut count = 0;
        while source.next_block(None).unwrap().is_some() {
            assert!(source.block.capacity() <= 5760);
            count += 1;
        }
        assert_eq!(count, 2000);
        let mut source = UnlaceSource::probe(Cursor::new(document(3, 0, 312, false)), None)
            .unwrap()
            .unwrap();
        source.next_block(None).unwrap();
        assert!(source.next_block(Some(&|| true)).is_err());
    }
    #[test]
    fn strict_metadata_rejections_and_all_entrypoints_agree() {
        use super::super::decode::{
            decode_audio_bytes, decode_audio_bytes_shared_channels, decode_audio_file,
        };
        use bytes::Bytes;
        for (data, reason) in [
            (
                &include_bytes!("../../../tests/fixtures/opus/opus_sf16.webm")[..],
                "InputRateMismatch",
            ),
            (
                &include_bytes!("../../../tests/fixtures/opus/opus_tone_webm_live.webm")[..],
                "PaddingExceedsDuration",
            ),
        ] {
            assert!(format!("{:#}", decode_audio_bytes(data).unwrap_err()).contains(reason));
            assert!(
                format!(
                    "{:#}",
                    decode_audio_bytes_shared_channels(Bytes::copy_from_slice(data)).unwrap_err()
                )
                .contains(reason)
            );
            let mut file = tempfile::NamedTempFile::with_suffix(".webm").unwrap();
            std::io::Write::write_all(&mut file, data).unwrap();
            assert!(
                format!(
                    "{:#}",
                    decode_audio_file(file.path().to_str().unwrap()).unwrap_err()
                )
                .contains(reason)
            );
        }
        let data = Bytes::from(document(40, 30_000_000, 312, true));
        let mono = decode_audio_bytes(&data).unwrap();
        let split = decode_audio_bytes_shared_channels(data.clone()).unwrap();
        assert_eq!(split.len(), 2);
        assert!(split.iter().all(|c| c.len() == mono.len()));
        let mut file = tempfile::NamedTempFile::with_suffix(".webm").unwrap();
        std::io::Write::write_all(&mut file, &data).unwrap();
        assert_eq!(
            decode_audio_file(file.path().to_str().unwrap()).unwrap(),
            mono
        );
    }

    #[test]
    fn live_unknown_size_clean_eof_and_truncated_payload_are_distinct() {
        use super::super::decode::decode_audio_bytes;
        let finite = document(4, 0, 312, false);
        let expected = decode_audio_bytes(&finite).unwrap();
        let mut live = finite.clone();
        for id in [[0x18, 0x53, 0x80, 0x67], [0x1f, 0x43, 0xb6, 0x75]] {
            let positions = finite
                .windows(4)
                .enumerate()
                .filter_map(|(i, b)| (b == id).then_some(i + 4))
                .collect::<Vec<_>>();
            for position in positions {
                let width = finite[position].leading_zeros() as usize + 1;
                live[position] = ((1u16 << (9 - width)) - 1) as u8;
                live[position + 1..position + width].fill(0xff);
            }
        }
        assert_eq!(decode_audio_bytes(&live).unwrap(), expected);
        assert!(decode_audio_bytes(&live[..live.len() - 1]).is_err());
    }

    #[test]
    fn extreme_container_timestamps_return_error_without_panicking() {
        use super::super::decode::decode_audio_bytes;
        let mut data = document(2, 0, 312, false);
        let scale = data
            .windows(3)
            .position(|b| b == [0x2a, 0xd7, 0xb1])
            .unwrap()
            + 4;
        data[scale..scale + 8].copy_from_slice(&1_000_000_000_000_000_000u64.to_be_bytes());
        let stamps = data
            .windows(2)
            .enumerate()
            .filter_map(|(i, b)| (b == [0xe7, 0x88]).then_some(i + 2))
            .collect::<Vec<_>>();
        data[stamps[1]..stamps[1] + 8].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(decode_audio_bytes(&data).is_err());
    }

    #[test]
    fn nonopus_matroska_with_late_tracks_uses_legacy_decoder() {
        use super::super::decode::{decode_audio_bytes, decode_audio_file};
        let data = include_bytes!("../../../tests/fixtures/unlace/nonopus-vorbis.mka");
        // Checksummed metadata is now supported. Late Tracks still require
        // the existing generic demux for non-Opus codecs.
        let late = include_bytes!("../../../tests/fixtures/unlace/nonopus-late-tracks.mka");
        let mut demux = Demuxer::new(
            std::io::Cursor::new(late),
            AudioSelection::First,
            DemuxLimits::default(),
        )
        .unwrap();
        let mut refused = false;
        loop {
            match demux.poll() {
                Err(_) => {
                    refused = true;
                    break;
                }
                Ok(DemuxEvent::End(_)) => break,
                _ => {}
            }
        }
        assert!(refused, "fixture must exercise an admission difference");
        let pcm = decode_audio_bytes(data).unwrap();
        assert!(!pcm.is_empty());
        assert_eq!(decode_audio_bytes(late).unwrap(), pcm);
        let mut file = tempfile::NamedTempFile::with_suffix(".mka").unwrap();
        std::io::Write::write_all(&mut file, data).unwrap();
        assert_eq!(
            decode_audio_file(file.path().to_str().unwrap()).unwrap(),
            pcm
        );
    }

    #[test]
    fn unidentified_codec_requires_positive_non_opus_selection() {
        use symphonia::core::{
            formats::{FormatOptions, probe::Hint},
            io::MediaSourceStream,
            meta::MetadataOptions,
        };
        let vorbis = include_bytes!("../../../tests/fixtures/unlace/nonopus-vorbis.mka");
        let opus = include_bytes!("../../../tests/fixtures/opus/opus_rate48.webm");
        for (data, should_allow) in [(vorbis.as_slice(), true), (opus.as_slice(), false)] {
            // Exhaust the test probe budget after the EBML signature, before
            // codec selection. The ordinary classifier still identifies both.
            let result = UnlaceSource::probe_with_budget(std::io::Cursor::new(data), None, 4);
            let error = result
                .err()
                .expect("bounded codec identification must fail");
            assert!(error.is::<CodecIdentificationError>());
            let format = symphonia::default::get_probe()
                .probe(
                    &Hint::new(),
                    MediaSourceStream::new(
                        Box::new(super::super::decode::BytesMediaSource::new(
                            bytes::Bytes::from_static(data),
                        )),
                        Default::default(),
                    ),
                    FormatOptions::default(),
                    MetadataOptions::default(),
                )
                .unwrap();
            assert_eq!(
                require_non_opus_after_identification_error(&*format, Some(error)).is_ok(),
                should_allow
            );
            assert_eq!(
                require_non_opus_after_identification_error(&*format, None).is_ok(),
                should_allow
            );
        }
        let conflict = include_bytes!("../../../tests/fixtures/opus/opus_sf16.webm");
        let error = UnlaceSource::probe(std::io::Cursor::new(conflict.as_slice()), None)
            .err()
            .unwrap();
        assert!(!error.is::<CodecIdentificationError>());
        assert!(format!("{error:#}").contains("InputRateMismatch"));
    }

    #[test]
    fn probe_budget_caps_reads_across_seeks_and_handles_short_reads() {
        let enabled = Arc::new(AtomicBool::new(true));
        let mut input = ProbeInput {
            inner: std::io::Cursor::new(vec![7u8; 32]),
            remaining: 5,
            bounded: Arc::clone(&enabled),
        };
        let mut buf = [0u8; 16];
        assert_eq!(input.read(&mut buf).unwrap(), 5);
        input.seek(SeekFrom::Start(0)).unwrap();
        assert!(input.read(&mut buf).is_err());
        enabled.store(false, Ordering::Relaxed);
        assert_eq!(input.read(&mut buf).unwrap(), 16);
        struct ShortReads(std::io::Cursor<Vec<u8>>);
        impl Read for ShortReads {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                let n = b.len().min(1);
                self.0.read(&mut b[..n])
            }
        }
        impl Seek for ShortReads {
            fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
                self.0.seek(p)
            }
        }
        let mut source = UnlaceSource::probe(
            ShortReads(std::io::Cursor::new(document(2, 0, 312, false))),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(source.next_block(None).unwrap().unwrap().len(), 2880 - 312);
    }

    #[test]
    fn unknown_codec_falls_back_before_pcm_but_invalid_opus_does_not() {
        use std::io::Cursor;
        let mut unknown = document(2, 0, 312, false);
        let index = unknown.windows(6).position(|p| p == b"A_OPUS").unwrap();
        unknown[index..index + 6].copy_from_slice(b"A_TEST");
        assert!(
            UnlaceSource::probe(Cursor::new(unknown), None)
                .unwrap()
                .is_none()
        );
        let mut gain = document(2, 0, 312, false);
        let head = gain.windows(8).position(|p| p == b"OpusHead").unwrap();
        gain[head + 16] = 1;
        assert!(UnlaceSource::probe(Cursor::new(gain), None).is_err());
    }
    #[test]
    fn stereo_single_pass_matches_streamed_channels_in_order() {
        use super::super::decode::{decode_audio_bytes_shared_channels, load_audio_channels};
        use super::super::opus::CHANNEL_DECODE_PASSES;
        use super::super::pcm_source::PcmSource;
        use bytes::Bytes;
        let data = Bytes::from_static(include_bytes!(
            "../../../tests/fixtures/unlace/late_stereo.webm"
        ));
        let before = CHANNEL_DECODE_PASSES.with(|count| count.get());
        let split = decode_audio_bytes_shared_channels(data.clone()).unwrap();
        assert_eq!(CHANNEL_DECODE_PASSES.with(|count| count.get()), before + 1);
        assert_eq!(split.len(), 2);
        assert_ne!(split[0], split[1]);
        for (channel, expected) in split.iter().enumerate() {
            let pcm = PcmSource::from_bytes(data.clone(), None, ChannelSelect::One(channel))
                .unwrap()
                .drain_to_vec(None)
                .unwrap();
            assert_eq!(&pcm, expected);
        }
        let mut file = tempfile::NamedTempFile::with_suffix(".webm").unwrap();
        std::io::Write::write_all(&mut file, &data).unwrap();
        assert_eq!(
            load_audio_channels(file.path().to_str().unwrap()).unwrap(),
            split
        );
        assert_eq!(CHANNEL_DECODE_PASSES.with(|count| count.get()), before + 2);
    }
    #[test]
    fn multiple_tracks_and_selected_track_mismatch_are_errors() {
        for (second_default, reason) in [
            (false, "Multiple enabled WebM audio tracks"),
            (true, "WebM audio track selection mismatch"),
        ] {
            let input = document_with_tracks(2, 0, 312, false, Some(second_default));
            let result = UnlaceSource::probe(std::io::Cursor::new(input), None);
            assert!(
                result
                    .err()
                    .is_some_and(|e| format!("{e:#}").contains(reason)),
                "expected: {reason}"
            );
        }
    }
}
