//! Admit the default AAC track and reconcile the two demuxers' metadata.
use std::io::{Seek, SeekFrom};

use super::{Demux, Reader, SourceStream};
use anyhow::{Context, Result, bail, ensure};
use symphonia::core::{
    codecs::audio::well_known::CODEC_ID_AAC,
    formats::{FormatOptions, FormatReader, TrackType, probe::Hint},
    io::{MediaSource, MediaSourceStream},
    meta::MetadataOptions,
};
use unlace::demux::{AudioSelection, DemuxEvent, DemuxLimits, Demuxer};

const MAX_HEADER_BYTES: u64 = 8 * 1024 * 1024;
const MAX_AU_BYTES: usize = 64 * 1024;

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

pub(super) fn open(input: Reader) -> Result<Option<(Demux, Vec<u8>)>> {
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

    strict_open(format, u64::from(track_id), generic_asc.as_deref()).map(Some)
}

fn strict_open(
    format: Format,
    track_id: u64,
    generic_asc: Option<&[u8]>,
) -> Result<(Demux, Vec<u8>)> {
    let mut stream = format.into_inner();
    stream.seek(SeekFrom::Start(0))?;
    let mut limits = DemuxLimits::default();
    limits.block.max_block_size = 1024 * 1024;
    limits.block.max_frame_size = MAX_AU_BYTES;
    limits.block.max_frames = 256;
    limits.framing.max_payload_size = 1024 * 1024;
    let mut demux = Demuxer::new(stream, AudioSelection::Number(track_id), limits)?;
    read_header(&mut demux)?;
    let track = demux
        .tracks()
        .iter()
        .find(|t| t.number == track_id)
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
            reader: Box::new(demux),
            track_id,
            tick_ns,
            codec_delay_ns,
            first_timestamp: None,
        },
        asc,
    ))
}

fn read_header(demux: &mut Demuxer<SourceStream>) -> Result<()> {
    loop {
        ensure!(
            demux.position() <= MAX_HEADER_BYTES,
            "Matroska AAC header exceeds probe budget"
        );
        match demux
            .poll()
            .context("Invalid or unsupported Matroska AAC header")?
        {
            DemuxEvent::TracksReady => break,
            DemuxEvent::Yield => {}
            DemuxEvent::NeedInput => bail!("Matroska AAC source would block"),
            _ => bail!("Matroska ended before AAC track metadata"),
        }
    }
    ensure!(
        demux.position() <= MAX_HEADER_BYTES,
        "Matroska AAC header exceeds probe budget"
    );
    Ok(())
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
            legacy_lc_asc(track)
        }
        _ => bail!("Unsupported Matroska AAC codec ID"),
    }
}

fn legacy_lc_asc(track: &unlace::demux::Track) -> Result<Vec<u8>> {
    let audio = track
        .audio
        .context("Missing legacy AAC LC audio settings")?;
    ensure!(
        audio.output_sampling_frequency == audio.sampling_frequency,
        "Legacy AAC LC cannot declare a different output sampling frequency"
    );
    let rate_index = [
        96000., 88200., 64000., 48000., 44100., 32000., 24000., 22050., 16000., 12000., 11025.,
        8000., 7350.,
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
