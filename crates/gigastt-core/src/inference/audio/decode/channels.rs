//! Per-channel (non-mixing) container decode.

use anyhow::Result;
use bytes::Bytes;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::formats::FormatReader;

use super::super::aac::{try_decode_planes_bytes, try_decode_planes_path};
use super::super::input::{Abort, Container, Input};
use super::super::opus::{OPUS_DECODE_RATE, OpusTrack, decode_opus_channels};
use super::super::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k, SampleRate};
use super::super::{check_decode_abort, resolve_budget, whole_buffer_limit_secs};
use super::packets::Packets;

/// Decode an audio file to one f32 sample vector per channel at 16 kHz.
///
/// Same probe/decode/resample pipeline as [`super::decode_audio_file`], but keeps
/// channels separate. The mono mix path remains unchanged.
#[cfg(feature = "file-decode")]
pub fn load_audio_channels(path: &str) -> Result<Vec<Vec<f32>>> {
    load_audio_channels_bounded(path, None)
}

/// `channels=split` decode with an explicit operator length budget. This path
/// holds every channel's decoded buffer in RAM at once, so it is bounded by at
/// least the whole-buffer safety ceiling; the server threads the request's
/// `--max-audio-secs` here, the public wrapper passes `None` (ceiling only).
#[cfg(feature = "file-decode")]
pub(crate) fn load_audio_channels_bounded(
    path: &str,
    max_audio_secs: Option<f64>,
) -> Result<Vec<Vec<f32>>> {
    if let Some(planes) = try_decode_planes_path(path, max_audio_secs)? {
        return Ok(planes);
    }
    Input::Path(path).decode(max_audio_secs, None)
}

/// Decode raw audio bytes to one f32 sample vector per channel at 16 kHz.
#[cfg(feature = "file-decode")]
pub fn decode_audio_bytes_shared_channels(data: Bytes) -> Result<Vec<Vec<f32>>> {
    decode_audio_bytes_shared_channels_bounded(data, None)
}

/// `channels=split` byte decode with an explicit operator length budget — the
/// bytes twin of the crate-internal path decoder. `None` behaves exactly like
/// [`decode_audio_bytes_shared_channels`] (the whole-buffer safety ceiling); a
/// `Some(secs)` from the server's `--max-audio-secs` lowers it. Public so the
/// server can thread the operator limit into its own `channels=split` decode.
#[cfg(feature = "file-decode")]
pub fn decode_audio_bytes_shared_channels_bounded(
    data: Bytes,
    max_audio_secs: Option<f64>,
) -> Result<Vec<Vec<f32>>> {
    decode_audio_bytes_shared_channels_bounded_with_abort(data, max_audio_secs, None)
}

/// Bounded channel decode with cooperative checks between codec and resampler calls.
/// A true predicate returns typed [`GigasttError::Cancelled`](crate::error::GigasttError::Cancelled).
/// `None` preserves the existing decode path; active native calls are not interrupted.
#[cfg(feature = "file-decode")]
pub fn decode_audio_bytes_shared_channels_bounded_with_abort(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Vec<Vec<f32>>> {
    check_decode_abort(abort)?;
    if let Some(planes) = try_decode_planes_bytes(data.clone(), max_audio_secs, abort)? {
        check_decode_abort(abort)?;
        return Ok(planes);
    }
    Input::Bytes(data).decode(max_audio_secs, abort)
}

impl Input<'_> {
    fn decode(self, limit: Option<f64>, abort: Abort<'_>) -> Result<Vec<Vec<f32>>> {
        let limit = Some(whole_buffer_limit_secs(limit));
        let label = match &self {
            Self::Path(path) => {
                let ext = std::path::Path::new(path).extension().unwrap_or_default();
                std::borrow::Cow::Owned(format!("format={}", ext.to_string_lossy()))
            }
            Self::Bytes(_) => std::borrow::Cow::Borrowed("bytes"),
        };
        match self.probe(limit, abort)? {
            Container::Packets(mut format) => decode_channels(&mut *format, &label, limit, abort),
            #[cfg(not(feature = "legacy-webm-opus"))]
            Container::Unlace(stream) => stream.drain_channels(abort),
        }
    }
}

fn decode_channels(
    format: &mut dyn FormatReader,
    source_label: &str,
    limit: Option<f64>,
    abort: Abort<'_>,
) -> Result<Vec<Vec<f32>>> {
    let track = super::audio_track(format)?;
    let (info, params, sample_rate, channels) = track;
    // Opus always emits 48 kHz PCM, regardless of the container's rate tag.
    let is_opus = params.codec == CODEC_ID_OPUS;
    let pcm_rate = if is_opus {
        OPUS_DECODE_RATE
    } else {
        sample_rate
    };
    let budget = resolve_budget(limit, pcm_rate);
    tracing::info!("Audio ({source_label}): {pcm_rate}Hz, {channels}ch (split)");

    let (source_frames, acc) = if is_opus {
        let track = OpusTrack {
            id: info.id,
            channels,
        };
        let decoded = decode_opus_channels(format, track, budget, abort)?;
        stage_opus(decoded, abort)?
    } else {
        let hint = info
            .num_frames
            .filter(|&n| n > 0 && n <= budget.0 as u64)
            .map(|n| n as usize);
        Packets::new(track, budget, hint)?.read(format, abort, None)?
    };
    finish(acc, source_frames, pcm_rate, abort)
}

fn stage_opus(decoded: Vec<Vec<f32>>, abort: Abort<'_>) -> Result<(usize, Vec<ResampleTo16k>)> {
    let source_frames = decoded.first().map_or(0, Vec::len);
    let mut acc = Vec::with_capacity(decoded.len());
    for samples in decoded {
        let mut chan = ResampleTo16k::new(SampleRate(OPUS_DECODE_RATE), Some(samples.len()));
        for piece in samples.chunks(RESAMPLE_STAGING_FRAMES) {
            check_decode_abort(abort)?;
            chan.stage().extend_from_slice(piece);
            chan.flush_full()?;
        }
        acc.push(chan);
    }
    Ok((source_frames, acc))
}

fn finish(
    acc: Vec<ResampleTo16k>,
    source_frames: usize,
    pcm_rate: u32,
    abort: Abort<'_>,
) -> Result<Vec<Vec<f32>>> {
    let duration_s = source_frames as f64 / pcm_rate as f64;
    tracing::info!(
        "Decoded {} channel(s), first channel {} samples at {}Hz ({:.1}s)",
        acc.len(),
        source_frames,
        pcm_rate,
        duration_s
    );

    let channel_count = acc.len();
    let per_channel = acc
        .into_iter()
        .map(|channel| {
            check_decode_abort(abort)?;
            channel.finish()
        })
        .collect::<Result<Vec<_>>>()?;
    if pcm_rate != 16000 {
        tracing::info!("Resampled {channel_count} channel(s) to 16kHz");
    }

    check_decode_abort(abort)?;
    Ok(per_channel)
}
