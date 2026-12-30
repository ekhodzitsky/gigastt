//! Resample each AAC plane incrementally; scans retain only correlation state.
use super::super::input::Abort;
use super::super::resample::{ResampleTo16k, SampleRate};
use super::super::{
    ChannelScan, DualMonoDetector, MAX_SAMPLE_RATE, audio_too_long_err, check_decode_abort,
    resolve_budget, whole_buffer_limit_secs,
};
use super::{
    input::{Reader, decode_reader},
    map_aac,
    matroska::MatroskaSource,
    probe::Transport,
    stream_options,
};
use anyhow::{Context, Result};
use bytes::Bytes;
use syom::{AacError, Frame};

pub(crate) fn try_decode_planes_bytes(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Abort<'_>,
) -> Result<Option<Vec<Vec<f32>>>> {
    let Some((transport, input)) = Reader::classify_bytes(data) else {
        return Ok(None);
    };
    decode_planes(transport, input, max_audio_secs, abort)
}

pub(crate) fn try_decode_planes_path(
    path: &str,
    max_audio_secs: Option<f64>,
) -> Result<Option<Vec<Vec<f32>>>> {
    let Some((transport, input)) = Reader::classify_path(path)? else {
        return Ok(None);
    };
    decode_planes(transport, input, max_audio_secs, None)
}

fn decode_planes(
    transport: Transport,
    input: Reader,
    limit: Option<f64>,
    abort: Abort<'_>,
) -> Result<Option<Vec<Vec<f32>>>> {
    ChannelDecoder::new(Some(whole_buffer_limit_secs(limit)), abort, true)
        .decode(transport, input)
        .map(|r| r.map(|(_, pcm)| pcm))
}

pub(crate) fn try_scan_bytes(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Abort<'_>,
) -> Result<Option<ChannelScan>> {
    let Some((transport, input)) = Reader::classify_bytes(data) else {
        return Ok(None);
    };
    ChannelDecoder::new(max_audio_secs, abort, false)
        .decode(transport, input)
        .map(|r| r.map(|(scan, _)| scan))
}

type ChannelResult = (ChannelScan, Vec<Vec<f32>>);

struct ChannelOptions {
    limit: Option<f64>,
    retain: bool,
}

struct ChannelDecoder<'a> {
    options: ChannelOptions,
    abort: Abort<'a>,
    state: Option<Channels>,
}

impl<'a> ChannelDecoder<'a> {
    fn new(limit: Option<f64>, abort: Abort<'a>, retain: bool) -> Self {
        Self {
            options: ChannelOptions { limit, retain },
            abort,
            state: None,
        }
    }

    fn decode(mut self, transport: Transport, input: Reader) -> Result<Option<ChannelResult>> {
        if transport != Transport::Matroska {
            return self.process(input);
        }
        let abort = self.abort;
        check_decode_abort(abort)?;
        let Some(mut source) = MatroskaSource::open(input, self.options.limit)? else {
            return Ok(None);
        };
        while let Some(block) = source.next_block(abort)? {
            let count = block.planes.len();
            self.channels(block.rate, count, None)?
                .push(block.len(), &block.planes, abort)?;
            if !self.options.retain && count != 2 {
                break;
            }
        }
        self.finish()
    }

    fn process(mut self, mut input: Reader) -> Result<Option<ChannelResult>> {
        let mut failure = None;
        let mut header_only = false;
        let result = decode_reader(
            &mut input,
            stream_options(self.options.limit),
            |frame, presentation| {
                let count = frame.planar.len();
                if let Err(error) = self.consume_frame(frame, presentation) {
                    failure = Some(error);
                    return Err(AacError::decode("AAC channel consumer failed"));
                }
                // Implicit HE-AAC v2 can advertise mono but decode to stereo.
                if !self.options.retain && count != 2 {
                    header_only = true;
                    return Err(AacError::decode("AAC non-stereo scan complete"));
                }
                Ok(())
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
        match result {
            Err(AacError::NotAac) => Ok(None),
            Err(error) if !header_only => Err(map_aac(error)),
            _ => self.finish(),
        }
    }

    fn consume_frame(&mut self, frame: Frame<'_>, presentation: Option<u64>) -> Result<()> {
        let abort = self.abort;
        check_decode_abort(abort)?;
        self.channels(frame.sample_rate, frame.planar.len(), presentation)?
            .push(frame.samples, frame.planar, abort)
    }

    fn channels(
        &mut self,
        rate: u32,
        count: usize,
        presentation: Option<u64>,
    ) -> Result<&mut Channels> {
        match &mut self.state {
            Some(state) => {
                anyhow::ensure!(
                    rate == state.rate && count == state.resamplers.len(),
                    "AAC rate or channel count changed"
                );
                Ok(state)
            }
            slot @ None => {
                Ok(slot.insert(Channels::new(rate, count, &self.options, presentation)?))
            }
        }
    }

    fn finish(self) -> Result<Option<ChannelResult>> {
        let abort = self.abort;
        let mut state = self.state.context("No audio track found")?;
        let channels = state.resamplers.len();
        let mut output = Vec::with_capacity(channels);
        if self.options.retain {
            // Return the resamplers' owning PCM buffers directly. Avoid copying
            // each ready chunk into an intermediate buffer and then a second
            // growing whole-channel buffer.
            for resampler in state.resamplers {
                check_decode_abort(abort)?;
                output.push(resampler.finish()?);
            }
        } else {
            for (resampler, ready) in state.resamplers.iter_mut().zip(&mut state.ready) {
                check_decode_abort(abort)?;
                resampler.finish_into(ready)?;
            }
            state.consume();
        }
        check_decode_abort(abort)?;
        Ok(Some((
            ChannelScan {
                channels,
                dual_mono: state.detector.is_dual_mono(),
            },
            output,
        )))
    }
}

/// Limit speculative reservation from media metadata to 16 MiB of total
/// resampled PCM, independently of the whole-buffer decode limit. Larger or
/// out-of-budget hints fall back to the existing incremental growth.
const MAX_HINT_PCM_BYTES: u64 = 16 * 1024 * 1024;

fn retained_source_hint(
    presentation: Option<u64>,
    source_rate: u32,
    channels: usize,
    max_samples: usize,
) -> Option<usize> {
    let frames = usize::try_from(presentation?).ok()?;
    if frames == 0 || frames > max_samples || channels == 0 {
        return None;
    }
    let bytes = (frames as u64)
        .checked_mul(16_000)?
        .checked_div(source_rate.into())?
        .checked_mul(channels as u64)?
        .checked_mul(size_of::<f32>() as u64)?;
    (bytes <= MAX_HINT_PCM_BYTES).then_some(frames)
}

struct Channels {
    rate: u32,
    frames: usize,
    max_samples: usize,
    limit_secs: f64,
    resamplers: Vec<ResampleTo16k>,
    ready: Vec<Vec<f32>>,
    detector: DualMonoDetector,
}

impl Channels {
    fn new(
        rate: u32,
        channels: usize,
        options: &ChannelOptions,
        presentation: Option<u64>,
    ) -> Result<Self> {
        let ChannelOptions { limit, retain } = *options;
        anyhow::ensure!(
            rate > 0 && rate <= MAX_SAMPLE_RATE,
            "Unsupported sample rate: {}Hz",
            rate
        );
        anyhow::ensure!(channels > 0, "No AAC channels");
        let (max_samples, limit_secs) = resolve_budget(limit, rate);
        let hint = if retain {
            retained_source_hint(presentation, rate, channels, max_samples)
        } else {
            None
        };
        Ok(Self {
            rate,
            frames: 0,
            max_samples,
            limit_secs,
            resamplers: (0..channels)
                .map(|_| ResampleTo16k::new(SampleRate(rate), hint))
                .collect(),
            // Only a scan drains intermediate PCM for correlation.
            ready: if retain {
                Vec::new()
            } else {
                vec![Vec::new(); channels]
            },
            detector: DualMonoDetector::new(),
        })
    }

    fn push(
        &mut self,
        samples: usize,
        planes: &[impl AsRef<[f32]>],
        abort: Abort<'_>,
    ) -> Result<()> {
        self.frames = self
            .frames
            .checked_add(samples)
            .context("AAC sample count overflow")?;
        if self.frames > self.max_samples {
            return Err(audio_too_long_err(self.frames, self.rate, self.limit_secs));
        }
        for (i, (resampler, plane)) in self.resamplers.iter_mut().zip(planes).enumerate() {
            check_decode_abort(abort)?;
            resampler.stage().extend_from_slice(plane.as_ref());
            resampler.flush_full()?;
            if let Some(ready) = self.ready.get_mut(i) {
                resampler.drain_ready_into(ready);
            }
        }
        self.consume();
        Ok(())
    }

    fn consume(&mut self) {
        if let [left, right] = &self.ready[..] {
            self.detector.push(left, right);
        }
        for ready in &mut self.ready {
            ready.clear();
        }
    }
}

#[cfg(test)]
mod tests;
