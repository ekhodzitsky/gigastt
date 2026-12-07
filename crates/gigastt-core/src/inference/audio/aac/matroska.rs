//! Raw AAC access units from Matroska. Symphonia identifies the default audio
//! track, while Unlace verifies admitted container structure and Syom decodes AAC.
use std::io::{Seek, SeekFrom};

use anyhow::bail;
use anyhow::{Context, Result, ensure};
use symphonia::core::{
    codecs::audio::well_known::CODEC_ID_AAC,
    formats::{FormatOptions, FormatReader, TrackType, probe::Hint},
    io::{MediaSource, MediaSourceStream},
    meta::MetadataOptions,
};
use syom::{Decoder, Frame};

use super::super::pcm_source::ChannelSelect;
use super::super::{MAX_SAMPLE_RATE, audio_too_long_err, check_decode_abort, resolve_budget};
use super::{AacBlock, append_mono_planes, input::Reader, map_aac, stream_options};

const MAX_HEADER_BYTES: usize = 8 * 1024 * 1024;
const MAX_BLOCK_PCM_BYTES: usize = 16 * 1024 * 1024;
const MAX_AU_BYTES: usize = 64 * 1024;

pub(super) fn sniff(data: &[u8]) -> bool {
    data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3])
}
// Reuse the existing generic demux admission semantics for all codecs.
impl MediaSource for Reader {
    fn is_seekable(&self) -> bool {
        true
    }
    fn byte_len(&self) -> Option<u64> {
        match self {
            Reader::File(file) => file.metadata().ok().map(|m| m.len()),
            Reader::Buffered(file) => file.get_ref().metadata().ok().map(|m| m.len()),
            Reader::Mem(cursor) => Some(cursor.get_ref().len() as u64),
        }
    }
}

type Format = Box<dyn FormatReader + 'static>;
type SourceStream = MediaSourceStream<'static>;
struct Demux {
    demux: Box<unlace::demux::Demuxer<SourceStream>>,
    tick_ns: i128,
    codec_delay_ns: u64,
    first_timestamp: Option<i128>,
}
pub(super) struct MatroskaSource {
    demux: Demux,
    decoder: Decoder,
    track_id: u32,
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
        if !matches!(bytes, Some(n) if n<=MAX_BLOCK_PCM_BYTES) {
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

fn generic_probe(stream: SourceStream) -> Result<Format> {
    symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .context("Cannot identify Matroska audio codec")
}

impl MatroskaSource {
    pub(super) fn open(input: Reader, limit: Option<f64>) -> Result<Option<Self>> {
        // Codec identification alone is not an admission decision. In
        // particular, the strict Opus path accepts some headers that the
        // generic demux cannot identify; leave those to existing consumers.
        let Ok(format) = generic_probe(MediaSourceStream::new(Box::new(input), Default::default()))
        else {
            return Ok(None);
        };
        let Some(track) = format.default_track(TrackType::Audio) else {
            return Ok(None);
        };
        let Some(params) = track.codec_params.as_ref().and_then(|p| p.audio()) else {
            return Ok(None);
        };
        if params.codec != CODEC_ID_AAC {
            return Ok(None);
        }
        let track_id = track.id;
        let generic_asc = params
            .extra_data
            .as_ref()
            .filter(|d| !d.is_empty())
            .map(|d| d.to_vec());
        let (demux, asc) = Self::strict_open(format, track_id, generic_asc.as_deref())?;
        let decoder = Decoder::from_asc(&asc, stream_options(limit)).map_err(map_aac)?;
        Ok(Some(Self {
            demux,
            decoder,
            track_id,
            limit,
            raw_frames: 0,
            rate: None,
            channels: None,
            delay_remaining: None,
            finished: false,
        }))
    }

    fn strict_open(
        format: Format,
        track_id: u32,
        generic_asc: Option<&[u8]>,
    ) -> Result<(Demux, Vec<u8>)> {
        use unlace::demux::{AudioSelection, DemuxEvent, DemuxLimits, Demuxer};
        let mut stream = format.into_inner();
        stream.seek(SeekFrom::Start(0))?;
        let mut limits = DemuxLimits::default();
        limits.block.max_block_size = 1024 * 1024;
        limits.block.max_frame_size = MAX_AU_BYTES;
        limits.block.max_frames = 256;
        limits.framing.max_payload_size = 1024 * 1024;
        let mut demux = Demuxer::new(stream, AudioSelection::Number(u64::from(track_id)), limits)?;
        loop {
            ensure!(
                demux.position() <= MAX_HEADER_BYTES as u64,
                "Matroska AAC header exceeds probe budget"
            );
            match demux.poll() {
                Ok(DemuxEvent::TracksReady) => break,
                Ok(DemuxEvent::Yield) => {}
                Ok(DemuxEvent::NeedInput) => bail!("Matroska AAC source would block"),
                Ok(_) => bail!("Matroska ended before AAC track metadata"),
                Err(error) => {
                    return Err(error).context("Invalid or unsupported Matroska AAC header");
                }
            }
        }
        ensure!(
            demux.position() <= MAX_HEADER_BYTES as u64,
            "Matroska AAC header exceeds probe budget"
        );
        let track = demux
            .tracks()
            .iter()
            .find(|t| t.number == u64::from(track_id))
            .context("Matroska AAC track not found")?;
        let asc = track_asc(track, generic_asc)?;
        let codec_delay_ns = track.codec_delay_ns;
        let tick_ns = i128::from(
            demux
                .info()
                .context("Missing Matroska timing metadata")?
                .timestamp_scale_ns,
        );
        Ok((
            Demux {
                demux: Box::new(demux),
                tick_ns,
                codec_delay_ns,
                first_timestamp: None,
            },
            asc,
        ))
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
        let mut block = NativeBlock::default();
        let Demux {
            demux,
            tick_ns,
            codec_delay_ns,
            first_timestamp,
        } = &mut self.demux;
        use unlace::demux::DemuxEvent;
        let mut origin = None;
        let mut index = 0u16;
        let mut padding = 0i64;
        let mut stamp = 0i128;
        loop {
            check_decode_abort(abort)?;
            match demux
                .poll()
                .context("Invalid or truncated Matroska AAC audio")?
            {
                DemuxEvent::Packet(packet) => {
                    ensure!(
                        packet.track_number == u64::from(self.track_id),
                        "Matroska AAC track mismatch"
                    );
                    if index == 0 {
                        origin = Some(packet.block_offset);
                        padding = packet.block_discard_padding_ns;
                        stamp = packet.block_timestamp_ns;
                    }
                    ensure!(
                        origin == Some(packet.block_offset)
                            && packet.lace_index == index
                            && padding == packet.block_discard_padding_ns,
                        "Discontinuous Matroska AAC lace sequence"
                    );
                    self.decoder
                        .decode_au(packet.data, |frame| block.push(frame))
                        .map_err(map_aac)?;
                    index += 1;
                    if index == packet.lace_count {
                        break;
                    }
                }
                DemuxEvent::Yield => {}
                DemuxEvent::NeedInput => bail!("Matroska AAC source would block"),
                DemuxEvent::TracksReady => bail!("Unexpected Matroska track change"),
                DemuxEvent::End(_) => {
                    ensure!(index == 0, "Matroska ended within AAC laced block");
                    return self.finish();
                }
            }
        }
        let first = *first_timestamp.get_or_insert(stamp);
        let delta = stamp
            .checked_sub(first)
            .and_then(|d| d.checked_mul(i128::from(block.rate)))
            .and_then(|d| d.checked_sub(self.raw_frames as i128 * 1_000_000_000))
            .and_then(i128::checked_abs)
            .context("Matroska AAC timestamp overflow")?;
        ensure!(
            delta <= *tick_ns * i128::from(block.rate),
            "Matroska AAC timeline gap or overlap"
        );
        let delay = ns_to_samples(*codec_delay_ns, block.rate)?;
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

// Matroska's deprecated LC CodecIDs explicitly supply the profile without
// CodecPrivate. Never infer LC merely from a generic AAC codec classification.
fn track_asc(track: &unlace::demux::Track, generic_asc: Option<&[u8]>) -> Result<Vec<u8>> {
    match track.codec_id.as_str() {
        "A_AAC" => {
            ensure!(
                !track.codec_private.is_empty()
                    && generic_asc == Some(track.codec_private.as_slice()),
                "Matroska AAC requires matching AudioSpecificConfig"
            );
            Ok(track.codec_private.clone())
        }
        "A_AAC/MPEG2/LC" | "A_AAC/MPEG4/LC" => {
            ensure!(
                track.codec_private.is_empty() && generic_asc.is_none(),
                "Legacy Matroska AAC LC has unexpected CodecPrivate"
            );
            let audio = track
                .audio
                .context("Missing legacy AAC LC audio settings")?;
            ensure!(
                audio.output_sampling_frequency == audio.sampling_frequency,
                "Legacy AAC LC cannot declare a different output sampling frequency"
            );
            let rate_index = [
                96000., 88200., 64000., 48000., 44100., 32000., 24000., 22050., 16000., 12000.,
                11025., 8000., 7350.,
            ]
            .iter()
            .position(|&rate| rate == audio.sampling_frequency)
            .context("Unsupported legacy AAC LC sampling frequency")?;
            // Match the former LC decoder's mono/stereo scope. Channel count
            // alone is insufficient to infer larger AAC channel configurations.
            ensure!(
                matches!(audio.channels, 1 | 2),
                "Unsupported legacy AAC LC channels"
            );
            let rate_index = u16::try_from(rate_index)?;
            let channels = u16::try_from(audio.channels)?;
            let asc = (2u16 << 11) | (rate_index << 7) | (channels << 3);
            Ok(asc.to_be_bytes().to_vec())
        }
        _ => bail!("Unsupported Matroska AAC codec ID"),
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

#[cfg(test)]
mod tests {
    use super::*;

    const CRC: &[u8] = include_bytes!("../../../../tests/fixtures/aac/speech.mka");
    const STRICT: &[u8] = include_bytes!("../../../../tests/fixtures/aac/speech-unlace.mka");

    fn open(data: &[u8]) -> MatroskaSource {
        MatroskaSource::open(Reader::bytes(bytes::Bytes::copy_from_slice(data)), None)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn test_matroska_aac_demux_selection_and_native_count() {
        let mut strict = open(STRICT);
        let mut checked = open(CRC);
        for source in [&mut strict, &mut checked] {
            let (mut blocks, mut frames) = (0, 0);
            while let Some(block) = source.next_block(None).unwrap() {
                assert_eq!(block.rate, 48000);
                assert_eq!(block.planes.len(), 1);
                assert_eq!(block.len(), 1024);
                blocks += 1;
                frames += block.len();
            }
            assert_eq!((blocks, frames), (189, 193536));
        }
    }

    #[test]
    fn test_matroska_aac_corrupt_header_crc_is_not_retried() {
        for offset in [57, 218, 296] {
            let mut bytes = CRC.to_vec();
            assert_eq!(&bytes[offset..offset + 2], &[0xbf, 0x84]);
            bytes[offset + 2] ^= 1;
            let error = MatroskaSource::open(Reader::bytes(bytes::Bytes::from(bytes)), None)
                .err()
                .expect("invalid header CRC must fail before PCM");
            assert!(format!("{error:#}").contains("CRC"), "{error:#}");
        }
    }

    #[test]
    fn test_matroska_aac_late_crc_is_not_retried() {
        for offset in [382, 632, 33924] {
            let mut bytes = CRC.to_vec();
            assert_eq!(&bytes[offset..offset + 2], &[0xbf, 0x84]);
            bytes[offset + 2] ^= 1;
            let mut source = open(&bytes);
            let mut count = 0;
            loop {
                match source.next_block(None) {
                    Ok(Some(block)) => count += block.len(),
                    Ok(None) => panic!("corrupt late CRC must not reach completion"),
                    Err(error) => {
                        assert!(format!("{error:#}").contains("CRC"), "{error:#}");
                        break;
                    }
                }
            }
            assert!(count <= 193536);
        }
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

    // Test-only independent bitwise IEEE CRC recipe for stored master payload.
    fn checked_master(id: u32, bytes: &[u8]) -> Vec<u8> {
        let mut crc = 0xffff_ffffu32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
            }
        }
        let mut payload = element(0xbf, &(!crc).to_le_bytes());
        payload.extend_from_slice(bytes);
        element(id, &payload)
    }

    #[test]
    fn test_legacy_matroska_aac_lc_without_asc() {
        let mut reader = unlace::demux::Demuxer::new(
            std::io::Cursor::new(CRC),
            unlace::demux::AudioSelection::First,
            Default::default(),
        )
        .unwrap();
        let mut aus = Vec::new();
        while aus.len() < 2 {
            if let unlace::demux::DemuxEvent::Packet(packet) = reader.poll().unwrap() {
                aus.push(packet.data.to_vec());
            }
        }
        let fixture = |codec: &[u8], private: Option<&[u8]>, rate: f64, channels: u64| {
            let mut track = num(0xd7, 1);
            track.extend(num(0x73c5, 1));
            track.extend(num(0x83, 2));
            track.extend(element(0x86, codec));
            if let Some(private) = private {
                track.extend(element(0x63a2, private));
            }
            let mut audio = element(0xb5, &rate.to_be_bytes());
            audio.extend(num(0x9f, channels));
            track.extend(element(0xe1, &audio));
            let mut info = num(0x2ad7b1, 1_000_000);
            info.extend(element(0x4d80, b"gigastt tests"));
            info.extend(element(0x5741, b"synthetic legacy LC fixture"));
            let mut segment = checked_master(0x1549a966, &info);
            segment.extend(checked_master(0x1654ae6b, &element(0xae, &track)));
            let mut cluster = num(0xe7, 0);
            for (timestamp, au) in [0i16, 21].into_iter().zip(&aus) {
                let mut block = vec![0x81];
                block.extend(timestamp.to_be_bytes());
                block.push(0x80);
                block.extend_from_slice(au);
                cluster.extend(element(0xa3, &block));
            }
            segment.extend(checked_master(0x1f43b675, &cluster));
            let mut ebml = element(0x4282, b"matroska");
            ebml.extend(num(0x4287, 4));
            ebml.extend(num(0x4285, 2));
            let mut file = element(0x1a45dfa3, &ebml);
            file.extend(element(0x18538067, &segment));
            file
        };

        // Explicit LC ASC 0x1188: object type 2, frequency index 3 (48 kHz),
        // mono channel configuration, 1024-sample frame.
        let modern = fixture(b"A_AAC", Some(&[0x11, 0x88]), 48000., 1);
        let expected = crate::inference::audio::decode_audio_bytes(&modern).unwrap();
        assert_eq!(expected.len(), 682);
        for codec in [b"A_AAC/MPEG2/LC".as_slice(), b"A_AAC/MPEG4/LC".as_slice()] {
            let legacy = fixture(codec, None, 48000., 1);
            let mut source = open(&legacy);
            assert_eq!(source.next_block(None).unwrap().unwrap().len(), 1024);
            assert_eq!(source.next_block(None).unwrap().unwrap().len(), 1024);
            assert!(source.next_block(None).unwrap().is_none());
            assert_eq!(
                crate::inference::audio::decode_audio_bytes(&legacy).unwrap(),
                expected
            );
        }
        for codec in [
            b"A_AAC".as_slice(),
            b"A_AAC/MPEG4/MAIN".as_slice(),
            b"A_AAC/MPEG4/LC/SBR".as_slice(),
        ] {
            assert!(
                crate::inference::audio::decode_audio_bytes(&fixture(codec, None, 48000., 1))
                    .is_err()
            );
        }
        assert!(
            crate::inference::audio::decode_audio_bytes(&fixture(
                b"A_AAC/MPEG4/LC",
                None,
                48100.,
                1
            ))
            .is_err()
        );
        assert!(
            crate::inference::audio::decode_audio_bytes(&fixture(
                b"A_AAC/MPEG4/LC",
                None,
                48000.,
                3
            ))
            .is_err()
        );
    }

    #[test]
    fn test_matroska_aac_laced_block_padding_and_delay() {
        // Extract two real AUs and establish a native PCM reference before
        // embedding them in a new Xiph-laced BlockGroup.
        let mut reference = open(STRICT);
        let mut expected = Vec::new();
        for _ in 0..2 {
            expected.extend(
                reference
                    .next_block(None)
                    .unwrap()
                    .unwrap()
                    .planes
                    .remove(0),
            );
        }
        let mut reader = unlace::demux::Demuxer::new(
            std::io::Cursor::new(STRICT),
            unlace::demux::AudioSelection::First,
            Default::default(),
        )
        .unwrap();
        let mut aus = Vec::new();
        while aus.len() < 2 {
            if let unlace::demux::DemuxEvent::Packet(packet) = reader.poll().unwrap() {
                aus.push(packet.data.to_vec());
            }
        }
        for pad in [-1_000_000i64, 1_000_000, 0, 41_666_667] {
            let mut track = num(0xd7, 1);
            track.extend(num(0x73c5, 1));
            track.extend(num(0x83, 2));
            track.extend(element(0x86, b"A_AAC"));
            track.extend(element(0x63a2, &[0x11, 0x88, 0x56, 0xe5, 0x00]));
            track.extend(num(0x56aa, 1_000_000)); // 48 priming samples
            let mut audio = element(0xb5, &48000f64.to_be_bytes());
            audio.extend(num(0x9f, 1));
            track.extend(element(0xe1, &audio));
            let mut info = num(0x2ad7b1, 1_000_000);
            info.extend(element(0x4d80, b"gigastt tests"));
            info.extend(element(0x5741, b"synthetic fixture"));
            let mut segment = element(0x1549a966, &info);
            segment.extend(element(0x1654ae6b, &element(0xae, &track)));
            let mut block = vec![0x81, 0, 0, 2, 1]; // Xiph lacing, 2 AUs
            let len = aus[0].len();
            block.extend(std::iter::repeat_n(255, len / 255));
            block.push((len % 255) as u8);
            block.extend_from_slice(&aus[0]);
            block.extend_from_slice(&aus[1]);
            let mut group = element(0xa1, &block);
            group.extend(element(0x75a2, &pad.to_be_bytes()));
            let mut cluster = num(0xe7, 0);
            cluster.extend(element(0xa0, &group));
            segment.extend(element(0x1f43b675, &cluster));
            let mut ebml = element(0x4282, b"matroska");
            ebml.extend(num(0x4287, 4));
            ebml.extend(num(0x4285, 2));
            let mut fixture = element(0x1a45dfa3, &ebml);
            fixture.extend(element(0x18538067, &segment));
            let mut source = open(&fixture);
            let block = source.next_block(None).unwrap().unwrap();
            let start = 48 + if pad < 0 { 48 } else { 0 };
            let end = expected.len()
                - if pad > 0 {
                    ns_to_samples(pad as u64, 48000).unwrap()
                } else {
                    0
                };
            assert_eq!(block.planes[0], expected[start..end]);
            if pad == 41_666_667 {
                assert_eq!(block.len(), 0);
                assert_eq!(source.raw_frames, 2048);
                assert!(source.next_block(Some(&|| true)).is_err());
            }
            assert!(source.next_block(None).unwrap().is_none());
        }
    }

    #[test]
    fn test_matroska_aac_native_trim_integral_and_once() {
        let mut block = NativeBlock {
            rate: 48000,
            planes: vec![vec![0., 1., 2., 3., 4.], vec![5., 6., 7., 8., 9.]],
        };
        let one = ns_to_samples(20833, 48000).unwrap();
        assert_eq!(one, 1);
        assert!(ns_to_samples(10000, 48000).is_err());
        block.trim(one, one).unwrap();
        assert_eq!(block.planes, vec![vec![1., 2., 3.], vec![6., 7., 8.]]);
        assert!(block.trim(2, 2).is_err());
    }
}
