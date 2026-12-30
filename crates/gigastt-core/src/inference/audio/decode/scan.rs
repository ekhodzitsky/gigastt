//! One-pass channel scan for `channels=split` without materializing the file.

use anyhow::Result;
use bytes::Bytes;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;

use super::super::input::{Abort, Input};
use super::super::{check_decode_abort, resolve_budget};
use super::packets::Packets;
use super::{
    DualMonoDetector, decode_audio_bytes_shared_channels_bounded_with_abort, is_dual_mono,
};

/// What a one-pass scan of a container's channels found.
#[cfg(feature = "file-decode")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelScan {
    /// Decoded channel count for AAC; container channel count for other formats.
    pub channels: usize,
    /// True only when there are exactly two and they are near-identical — a PBX
    /// that recorded the same mix to both. Transcribing those as two speakers
    /// would duplicate every word.
    pub dual_mono: bool,
}

#[cfg(feature = "file-decode")]
impl ChannelScan {
    /// Whether `channels=split` should fall back to the mono mix, and why.
    /// `None` means genuine stereo: split it.
    pub fn mono_fallback_reason(&self) -> Option<&'static str> {
        match self.channels {
            0 => Some("no channels"),
            1 => Some("mono audio"),
            2 if self.dual_mono => Some("dual-mono audio"),
            2 => None,
            _ => Some("more than two channels"),
        }
    }
}

/// Decide how `channels=split` should treat `data` **without materializing it**.
///
/// The split path used to answer this by decoding every channel of the whole
/// file and correlating the two in full, which is what pinned it to a duration
/// ceiling. Almost all of the answer is in the header: anything that is not
/// exactly two channels falls back to the mono mix, and that needs no decode at
/// all (AAC checks presentation channels in its first decoded frame). Only the
/// two-channel case has to look at the remaining audio, and
/// [`DualMonoDetector`] does that in one pass over six accumulators.
///
/// The correlation is taken on the **16 kHz resampled** channels, on the same
/// per-packet staging cadence the whole-buffer decode used, so it is the same
/// statistic on the same numbers — the verdict does not move.
///
/// OGG/Opus is the exception: this scan materializes its decoded channels
/// before correlation, retaining the whole-buffer decode ceiling.
#[cfg(feature = "file-decode")]
pub fn scan_channels(data: Bytes, max_audio_secs: Option<f64>) -> Result<ChannelScan> {
    scan_channels_inner(data, max_audio_secs, false, None).map(|prepared| prepared.scan)
}

fn scan_channels_inner(
    data: Bytes,
    max_audio_secs: Option<f64>,
    retain_decoded: bool,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<PreparedChannels> {
    check_decode_abort(abort)?;
    if let Some(scan) = super::super::aac::try_scan_bytes(data.clone(), max_audio_secs, abort)? {
        return Ok(PreparedChannels::scan_only(scan));
    }
    let mut format = Input::Bytes(data.clone()).probe_format(abort)?;
    let track = super::audio_track(&*format)?;
    let (_, params, sample_rate, channels) = track;
    if channels != 2 {
        return Ok(PreparedChannels::scan_only(ChannelScan {
            channels,
            dual_mono: false,
        }));
    }
    if params.codec == CODEC_ID_OPUS {
        return scan_opus(data, max_audio_secs, retain_decoded, abort);
    }

    let packets = Packets::new(track, resolve_budget(max_audio_secs, sample_rate), None)?;
    let mut detector = DualMonoDetector::new();
    let (_, planes) = packets.read(&mut *format, abort, Some(&mut detector))?;
    let mut tail = [Vec::new(), Vec::new()];
    for (mut plane, buffer) in planes.into_iter().zip(&mut tail) {
        check_decode_abort(abort)?;
        plane.finish_into(buffer)?;
    }
    detector.push(&tail[0], &tail[1]);
    check_decode_abort(abort)?;
    Ok(PreparedChannels::scan_only(ChannelScan {
        channels,
        dual_mono: detector.is_dual_mono(),
    }))
}

fn scan_opus(
    data: Bytes,
    max_audio_secs: Option<f64>,
    retain_decoded: bool,
    abort: Abort<'_>,
) -> Result<PreparedChannels> {
    let decoded =
        decode_audio_bytes_shared_channels_bounded_with_abort(data, max_audio_secs, abort)?;
    check_decode_abort(abort)?;
    let scan = ChannelScan {
        channels: decoded.len(),
        dual_mono: is_dual_mono(&decoded),
    };
    check_decode_abort(abort)?;
    let decoded = (retain_decoded && scan.mono_fallback_reason().is_none()).then_some(decoded);
    Ok(PreparedChannels { scan, decoded })
}

/// Channel decision with reusable PCM when the scan already decoded it in full.
#[derive(Debug)]
pub struct PreparedChannels {
    /// Full-recording channel decision.
    pub scan: ChannelScan,
    /// Existing scan PCM for genuine stereo VAD; absent for streaming scans and mono fallback.
    pub decoded: Option<Vec<Vec<f32>>>,
}

impl PreparedChannels {
    fn scan_only(scan: ChannelScan) -> Self {
        Self {
            scan,
            decoded: None,
        }
    }
}

/// Prepare the channel decision for a VAD-enabled split request.
/// Retains genuine stereo Opus PCM that the scan already materializes, under
/// the same whole-buffer duration ceiling. Other formats keep their streaming
/// scan and return no PCM. Mono fallback always uses the original container,
/// preserving its mix-before-resample behavior.
///
/// # Errors
/// Returns the same probe, decode and duration-limit errors as [`scan_channels`].
pub fn prepare_channels_for_vad(
    data: Bytes,
    max_audio_secs: Option<f64>,
) -> Result<PreparedChannels> {
    scan_channels_inner(data, max_audio_secs, true, None)
}

/// Scan channels with cooperative cancellation between decode steps.
/// `None` preserves [`scan_channels`] behavior. A true predicate returns typed
/// [`GigasttError::Cancelled`](crate::error::GigasttError::Cancelled); active
/// codec/resampler calls and full-buffer Opus correlation are not interrupted.
pub fn scan_channels_with_abort(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<ChannelScan> {
    scan_channels_inner(data, max_audio_secs, false, abort).map(|prepared| prepared.scan)
}

/// Prepare VAD channels with the cancellation contract of [`scan_channels_with_abort`].
/// `None` preserves [`prepare_channels_for_vad`] behavior.
pub fn prepare_channels_for_vad_with_abort(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<PreparedChannels> {
    scan_channels_inner(data, max_audio_secs, true, abort)
}
