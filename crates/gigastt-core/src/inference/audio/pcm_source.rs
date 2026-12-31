//! Incremental file/bytes PCM decoding, independent of recognition windows.
//!
//! The caller chooses how many absolute 16 kHz samples to make available and
//! when to release consumed samples. The source retains codec packet cadence,
//! channel selection, budget accounting and resampler EOF flushing.

use anyhow::Result;
use symphonia::core::codecs::audio::AudioDecoder;
use symphonia::core::formats::FormatReader;

use super::opus::OpusStream;
use super::resample::ResampleTo16k;
use super::wave::WaveSource;

mod fill;
mod open;
#[cfg(test)]
mod tests;

/// Which channel a PCM source yields.
///
/// The default file pipeline wants the mono mix; `channels=split` wants each
/// channel on its own, and needs it *streamed* — materializing every channel of
/// the whole file is what pinned that path to a duration ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChannelSelect {
    /// Mean of every channel present in the packet.
    Mono,
    /// A single channel, by zero-based index.
    One(usize),
}

/// Symphonia demuxes both native audio and the Opus fallback.
struct PacketSource {
    format: Box<dyn FormatReader>,
    track_id: u32,
    codec: PacketCodec,
    // Budget in decoded source frames, before resampling or selecting a channel.
    sample_rate: u32,
    source_frames: usize,
    max_samples: usize,
    limit_secs: f64,
    resampler: Box<ResampleTo16k>,
}

enum PacketCodec {
    Native {
        decoder: Box<dyn AudioDecoder>,
        interleaved: Vec<f32>,
    },
    Opus {
        stream: Box<OpusStream>,
        // Keep incomplete staging chunks across packets to preserve FIR cadence.
        pending: Vec<f32>,
    },
}

enum Source {
    Packets(PacketSource),
    #[cfg(not(feature = "legacy-webm-opus"))]
    Unlace {
        stream: Box<super::unlace::UnlaceSource>,
        resampler: Box<ResampleTo16k>,
        pending: Vec<f32>,
    },
    Wave(Box<WaveSource>),
    Aac(Box<super::aac::AacSource>),
}

/// Container-backed rolling 16 kHz PCM buffer.
///
/// Fill requests can overshoot by a codec block. Callers release consumed
/// prefixes as they progress; the source does not impose window geometry.
pub(super) struct PcmSource {
    src: Source,
    eof: bool,
    finished: bool,
    buf: Vec<f32>,
    buf_start_abs: usize,
    decoded_16k_total: usize,
    channel: ChannelSelect,
}

impl PcmSource {
    fn new(src: Source, channel: ChannelSelect) -> Self {
        Self {
            src,
            eof: false,
            finished: false,
            buf: Vec::new(),
            buf_start_abs: 0,
            decoded_16k_total: 0,
            channel,
        }
    }

    /// Exclusive absolute end position of the decoded PCM.
    pub(super) fn position(&self) -> usize {
        self.decoded_16k_total
    }

    /// True once the container has ended and the resampler has flushed.
    pub(super) fn is_eof(&self) -> bool {
        self.finished
    }

    /// Absolute start position and the retained PCM.
    pub(super) fn buffer(&self) -> (usize, &[f32]) {
        (self.buf_start_abs, &self.buf)
    }

    /// Release PCM before `start`, keeping any later samples already decoded.
    pub(super) fn retain_from(&mut self, start: usize) {
        let drop = start.saturating_sub(self.buf_start_abs).min(self.buf.len());
        if drop > 0 {
            self.buf.drain(..drop);
            self.buf_start_abs += drop;
        }
    }

    /// Materialize the remaining PCM, for flat-decode callers with a finite
    /// source-frame budget. Does not need any recognition window geometry.
    pub(super) fn drain_to_vec(
        mut self,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<Vec<f32>> {
        self.fill_to(usize::MAX, abort)?;
        Ok(self.buf)
    }
}
