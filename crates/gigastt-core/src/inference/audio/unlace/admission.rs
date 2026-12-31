//! Identify the default Opus stream before enforcing strict WebM metadata.
use super::super::{opus::OpusStream, pcm_source::ChannelSelect, resolve_budget};
use super::{Audio, Input, MAX_LACES, ProbeInput, RATE, UnlaceSource};
use anyhow::{Context, Result, bail, ensure};
use std::io::{Read, Seek, SeekFrom};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use symphonia::core::{
    codecs::audio::{AudioCodecParameters, CODEC_ID_NULL_AUDIO, well_known::CODEC_ID_OPUS},
    formats::{FormatOptions, FormatReader, TrackType, probe::Hint, well_known::FORMAT_ID_MKV},
    io::{MediaSource, MediaSourceStream},
    meta::MetadataOptions,
};
use unlace::demux::{AudioSelection, DemuxEvent, DemuxLimits, Demuxer};

const MAX_HEADER_BYTES: u64 = 8 * 1024 * 1024;

/// Only failure to identify the codec is eligible for generic re-identification.
#[derive(Debug, thiserror::Error)]
#[error("Cannot identify WebM audio codec")]
pub(in super::super) struct CodecIdentificationError(#[source] symphonia::core::errors::Error);

/// If the bounded probe could not identify a codec, preserve the existing
/// non-Opus decoder only when the ordinary probe positively identifies a
/// different Matroska audio codec. Recognized Opus failures never reach here.
pub(in super::super) fn require_non_opus_after_identification_error(
    format: &dyn FormatReader,
    error: Option<anyhow::Error>,
) -> Result<()> {
    let selected = audio_track(format).map(|(_, params)| params.codec);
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

fn audio_track(format: &dyn FormatReader) -> Option<(u64, &AudioCodecParameters)> {
    let track = format.default_track(TrackType::Audio)?;
    Some((u64::from(track.id), track.codec_params.as_ref()?.audio()?))
}

impl UnlaceSource {
    /// Probe without emitting PCM. Non-EBML/non-Opus callers may reopen their
    /// source for the legacy demuxer; recognized malformed input is an error.
    pub(in super::super) fn probe<R: Read + Seek + Send + Sync + 'static>(
        input: R,
        max_audio_secs: Option<f64>,
    ) -> Result<Option<Self>> {
        Self::probe_with_budget(input, max_audio_secs, MAX_HEADER_BYTES)
    }

    pub(super) fn probe_with_budget<R: Read + Seek + Send + Sync + 'static>(
        input: R,
        max_audio_secs: Option<f64>,
        header_bytes: u64,
    ) -> Result<Option<Self>> {
        let bounded = Arc::new(AtomicBool::new(true));
        let mut input = ProbeInput {
            inner: input,
            remaining: header_bytes as usize,
            bounded: Arc::clone(&bounded),
        };
        if !is_ebml(&mut input)? {
            return Ok(None);
        }
        let Some((stream, selection)) = identify(input)? else {
            return Ok(None);
        };
        let demux = read_header(stream, header_bytes)?;
        let (audio, pre_skip) = selection.validate(&demux, max_audio_secs)?;
        bounded.store(false, Ordering::Relaxed);
        Ok(Some(Self {
            demux,
            audio,
            pre_skip,
            block: Vec::new(),
            ended: false,
        }))
    }
}

fn is_ebml(input: &mut (impl Read + Seek)) -> Result<bool> {
    let mut signature = [0; 4];
    let result = input.read_exact(&mut signature);
    input.seek(SeekFrom::Start(0))?;
    match result {
        Ok(()) => Ok(signature == [0x1a, 0x45, 0xdf, 0xa3]),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e.into()),
    }
}

struct Selection {
    number: u64,
    channels: usize,
}

// Non-Opus files must not inherit unlace's narrower metadata admission.
fn identify(
    input: impl MediaSource + 'static,
) -> Result<Option<(MediaSourceStream<'static>, Selection)>> {
    let format = symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            MediaSourceStream::new(Box::new(input), Default::default()),
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(CodecIdentificationError)?;

    let Some((number, params)) = audio_track(&*format) else {
        return Ok(None);
    };
    if params.codec != CODEC_ID_OPUS {
        return Ok(None);
    }
    let channels = params.channels.as_ref().map_or(1, |c| c.count());
    Ok(Some((format.into_inner(), Selection { number, channels })))
}

fn read_header(mut input: MediaSourceStream<'static>, header_bytes: u64) -> Result<Demuxer<Input>> {
    input.seek(SeekFrom::Start(0))?;
    let mut limits = DemuxLimits::default();
    limits.block.max_block_size = 1024 * 1024;
    limits.block.max_frame_size = 64 * 1024;
    limits.block.max_frames = MAX_LACES;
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

    Ok(demux)
}

impl Selection {
    fn pre_skip(&self, demux: &Demuxer<Input>) -> Result<usize> {
        let mut tracks = demux
            .tracks()
            .iter()
            .filter(|t| t.enabled && t.track_type == 2);
        let track = tracks.next().context("No enabled WebM audio track")?;
        ensure!(
            track.codec_id == "A_OPUS" && track.number == self.number,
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
        ensure!(channels == self.channels, "WebM audio channel mismatch");
        Ok(usize::from(head.pre_skip_samples()))
    }

    fn validate(
        self,
        demux: &Demuxer<Input>,
        max_audio_secs: Option<f64>,
    ) -> Result<(Audio, usize)> {
        let pre_skip = self.pre_skip(demux)?;
        let channels = self.channels;
        let decoder = OpusStream::new(channels, ChannelSelect::Mono)?;

        let tick_ns = i128::from(
            demux
                .info()
                .context("Missing WebM timing metadata")?
                .timestamp_scale_ns,
        );
        let (max_frames, limit_secs) = resolve_budget(max_audio_secs, RATE);
        Ok((
            Audio {
                channels,
                track_number: self.number,
                decoder,
                raw_frames: 0,
                max_frames,
                limit_secs,
                first_timestamp: None,
                tick_ns,
            },
            pre_skip,
        ))
    }
}
