use super::super::decode::audio_track;
use super::super::input::{Container, Input};
use super::super::opus::{OPUS_DECODE_RATE, OpusStream};
use super::super::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k, SampleRate};
use super::super::{aac, resolve_budget, wave};
use super::{ChannelSelect, PacketCodec, PacketSource, PcmSource, Source};
use anyhow::{Context, Result};
use bytes::Bytes;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::formats::FormatReader;

impl PcmSource {
    pub(in super::super) fn open(
        path: &str,
        max_audio_secs: Option<f64>,
        channel: ChannelSelect,
    ) -> Result<Self> {
        Input::Path(path).open(channel, max_audio_secs)
    }

    /// Open a shared, seekable bytes buffer without copying the container.
    pub(in super::super) fn from_bytes(
        data: Bytes,
        max_audio_secs: Option<f64>,
        channel: ChannelSelect,
    ) -> Result<Self> {
        Input::Bytes(data).open(channel, max_audio_secs)
    }
}

impl Input<'_> {
    fn open(self, channel: ChannelSelect, limit: Option<f64>) -> Result<PcmSource> {
        let wave = match &self {
            Self::Path(path) => wave::try_open_path(path, channel, limit)?,
            Self::Bytes(data) => wave::try_open_bytes(data.clone(), channel, limit)?,
        };
        if let Some(wave) = wave {
            return Ok(PcmSource::new(Source::Wave(Box::new(wave)), channel));
        }
        let aac = match &self {
            Self::Path(path) => aac::try_open_path(path, channel, limit)?,
            Self::Bytes(data) => aac::try_open_bytes(data.clone(), channel, limit)?,
        };
        if let Some(aac) = aac {
            return Ok(PcmSource::new(Source::Aac(Box::new(aac)), channel));
        }
        let source = match self.probe(limit, None)? {
            Container::Packets(format) => {
                Source::Packets(PacketSource::new(format, channel, limit)?)
            }
            #[cfg(not(feature = "legacy-webm-opus"))]
            Container::Unlace(stream) => Source::Unlace {
                stream,
                resampler: Box::new(ResampleTo16k::new(SampleRate(OPUS_DECODE_RATE), None)),
                pending: Vec::with_capacity(RESAMPLE_STAGING_FRAMES),
            },
        };
        Ok(PcmSource::new(source, channel))
    }
}

impl PacketSource {
    fn new(
        format: Box<dyn FormatReader>,
        channel: ChannelSelect,
        limit: Option<f64>,
    ) -> Result<Self> {
        let (track, params, sample_rate, channels) = audio_track(&*format)?;
        let track_id = track.id;
        // Opus always decodes at 48 kHz, even when the container advertises a
        // different capture rate. Use the decode rate for both budget and FIR.
        let (codec, sample_rate) = if params.codec == CODEC_ID_OPUS {
            tracing::info!(
                "Audio (opus): container {sample_rate}Hz, decode {OPUS_DECODE_RATE}Hz, {channels}ch (streaming PCM)"
            );
            let stream = Box::new(OpusStream::new(channels, channel)?);
            let pending = Vec::with_capacity(RESAMPLE_STAGING_FRAMES);
            (PacketCodec::Opus { stream, pending }, OPUS_DECODE_RATE)
        } else {
            let decoder = symphonia::default::get_codecs()
                .make_audio_decoder(params, &AudioDecoderOptions::default())
                .context("Unsupported audio codec")?;
            tracing::info!("Audio: {sample_rate}Hz, {channels}ch (streaming PCM)");
            let codec = PacketCodec::Native {
                decoder,
                interleaved: Vec::new(),
            };
            (codec, sample_rate)
        };
        let (max_samples, limit_secs) = resolve_budget(limit, sample_rate);
        Ok(Self {
            format,
            track_id,
            codec,
            sample_rate,
            source_frames: 0,
            max_samples,
            limit_secs,
            resampler: Box::new(ResampleTo16k::new(SampleRate(sample_rate), None)),
        })
    }
}
