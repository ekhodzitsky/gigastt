//! Resample each AAC plane incrementally; scans retain only correlation state.
use super::super::resample::{ResampleTo16k, SampleRate};
use super::super::{
    ChannelScan, DualMonoDetector, MAX_SAMPLE_RATE, audio_too_long_err, check_decode_abort,
    resolve_budget, whole_buffer_limit_secs,
};
use super::{
    input::{Reader, decode_reader},
    map_aac,
    matroska::MatroskaSource,
    probe::{Transport, classify_file, classify_slice},
    stream_options,
};
use anyhow::{Context, Result};
use bytes::Bytes;
use syom::{AacError, Frame};

pub(crate) fn try_decode_planes_bytes(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Option<Vec<Vec<f32>>>> {
    let Some(transport) = classify_slice(&data) else {
        return Ok(None);
    };
    process_transport(
        transport,
        Reader::bytes(data),
        Some(whole_buffer_limit_secs(max_audio_secs)),
        abort,
        true,
    )
    .map(|r| r.map(|(_, pcm)| pcm))
}
pub(crate) fn try_decode_planes_path(
    path: &str,
    max_audio_secs: Option<f64>,
) -> Result<Option<Vec<Vec<f32>>>> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("Failed to open audio file: {path}"))?;
    let Some(transport) = classify_file(&mut file)? else {
        return Ok(None);
    };
    process_transport(
        transport,
        Reader::File(file),
        Some(whole_buffer_limit_secs(max_audio_secs)),
        None,
        true,
    )
    .map(|r| r.map(|(_, pcm)| pcm))
}
pub(crate) fn try_scan_bytes(
    data: Bytes,
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Option<ChannelScan>> {
    let Some(transport) = classify_slice(&data) else {
        return Ok(None);
    };
    process_transport(transport, Reader::bytes(data), max_audio_secs, abort, false)
        .map(|r| r.map(|(scan, _)| scan))
}

type ChannelResult = (ChannelScan, Vec<Vec<f32>>);
fn process_transport(
    transport: Transport,
    input: Reader,
    limit: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
    retain: bool,
) -> Result<Option<ChannelResult>> {
    if transport != Transport::Matroska {
        return process(input, limit, abort, retain);
    }
    check_decode_abort(abort)?;
    let Some(mut source) = MatroskaSource::open(input, limit)? else {
        return Ok(None);
    };
    let mut state: Option<Channels> = None;
    while let Some(block) = source.next_block(abort)? {
        if state.is_none() {
            state = Some(Channels::new_layout(
                block.rate,
                block.planes.len(),
                limit,
                retain,
                None,
            )?);
        }
        let refs: Vec<&[f32]> = block.planes.iter().map(Vec::as_slice).collect();
        if let Some(state) = &mut state {
            state.push_planes(block.rate, block.len(), &refs, abort)?;
        }
        if !retain && block.planes.len() != 2 {
            break;
        }
    }
    finish_channels(state, retain, abort)
}

fn process(
    mut input: Reader,
    limit: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
    retain: bool,
) -> Result<Option<ChannelResult>> {
    let mut state: Option<Channels> = None;
    let mut failure = None;
    let mut header_only = false;
    let result = decode_reader(&mut input, stream_options(limit), |frame, presentation| {
        let consumed = (|| -> Result<()> {
            check_decode_abort(abort)?;
            if state.is_none() {
                state = Some(Channels::new(&frame, limit, retain, presentation)?);
            }
            if let Some(state) = &mut state {
                state.push(&frame, abort)?;
            }
            Ok(())
        })();
        if let Err(error) = consumed {
            failure = Some(error);
            return Err(AacError::decode("AAC channel consumer failed"));
        }
        // Inspect the actual decoded layout (implicit HE-AAC v2 can advertise
        // mono in ADTS but produce stereo). Non-stereo needs no correlation.
        if !retain && frame.planar.len() != 2 {
            header_only = true;
            return Err(AacError::decode("AAC non-stereo scan complete"));
        }
        Ok(())
    });
    if let Some(error) = failure {
        return Err(error);
    }
    match result {
        Err(AacError::NotAac) => return Ok(None),
        Err(error) if !header_only => return Err(map_aac(error)),
        _ => {}
    }
    finish_channels(state, retain, abort)
}

fn finish_channels(
    state: Option<Channels>,
    retain: bool,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Option<ChannelResult>> {
    let mut state = state.context("No audio track found")?;
    let channels = state.resamplers.len();
    let mut output = Vec::with_capacity(channels);
    if retain {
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
    retain: bool,
}
impl Channels {
    fn new(
        frame: &Frame<'_>,
        limit: Option<f64>,
        retain: bool,
        presentation: Option<u64>,
    ) -> Result<Self> {
        Self::new_layout(
            frame.sample_rate,
            frame.planar.len(),
            limit,
            retain,
            presentation,
        )
    }
    fn new_layout(
        rate: u32,
        channels: usize,
        limit: Option<f64>,
        retain: bool,
        presentation: Option<u64>,
    ) -> Result<Self> {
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
            ready: vec![Vec::new(); channels],
            detector: DualMonoDetector::new(),
            retain,
        })
    }
    fn push(&mut self, frame: &Frame<'_>, abort: Option<&(dyn Fn() -> bool + Sync)>) -> Result<()> {
        self.push_planes(frame.sample_rate, frame.samples, frame.planar, abort)
    }
    fn push_planes(
        &mut self,
        rate: u32,
        samples: usize,
        planes: &[&[f32]],
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<()> {
        anyhow::ensure!(
            rate == self.rate && planes.len() == self.resamplers.len(),
            "AAC rate or channel count changed"
        );
        self.frames = self
            .frames
            .checked_add(samples)
            .context("AAC sample count overflow")?;
        if self.frames > self.max_samples {
            return Err(audio_too_long_err(self.frames, self.rate, self.limit_secs));
        }
        for ((resampler, ready), plane) in
            self.resamplers.iter_mut().zip(&mut self.ready).zip(planes)
        {
            check_decode_abort(abort)?;
            resampler.stage().extend_from_slice(plane);
            resampler.flush_full()?;
            if !self.retain {
                resampler.drain_ready_into(ready);
            }
        }
        self.consume();
        Ok(())
    }
    fn consume(&mut self) {
        if !self.retain && self.ready.len() == 2 {
            self.detector.push(&self.ready[0], &self.ready[1]);
        }
        for ready in &mut self.ready {
            ready.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reconstruct the previous retain path, including its two per-chunk
    // copies, so exact PCM parity is not a comparison of the new path to itself.
    fn former_retained_planes(data: Bytes) -> Vec<Vec<f32>> {
        let mut resamplers = Vec::new();
        let mut ready = Vec::new();
        let mut output = Vec::new();
        decode_reader(
            &mut Reader::bytes(data),
            stream_options(None),
            |frame, _| {
                if resamplers.is_empty() {
                    resamplers = (0..frame.planar.len())
                        .map(|_| ResampleTo16k::new(SampleRate(frame.sample_rate), None))
                        .collect::<Vec<_>>();
                    ready = vec![Vec::new(); frame.planar.len()];
                    output = vec![Vec::new(); frame.planar.len()];
                }
                for (((resampler, ready), output), plane) in resamplers
                    .iter_mut()
                    .zip(&mut ready)
                    .zip(&mut output)
                    .zip(frame.planar)
                {
                    resampler.stage().extend_from_slice(plane);
                    resampler.flush_full().unwrap();
                    resampler.drain_ready_into(ready);
                    output.append(ready);
                }
                Ok(())
            },
        )
        .unwrap();
        for ((resampler, ready), output) in resamplers.iter_mut().zip(&mut ready).zip(&mut output) {
            resampler.finish_into(ready).unwrap();
            output.append(ready);
        }
        output
    }

    fn assert_same_pcm(actual: &[Vec<f32>], expected: &[Vec<f32>]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn test_aac_retained_presentation_hint_is_bounded() {
        assert_eq!(
            retained_source_hint(Some(3_840_000), 48_000, 2, 3_840_000),
            Some(3_840_000)
        );
        assert_eq!(
            retained_source_hint(Some(3_840_001), 48_000, 2, 3_840_000),
            None
        );
        assert_eq!(
            retained_source_hint(Some(6_291_456), 48_000, 2, usize::MAX),
            Some(6_291_456)
        );
        assert_eq!(
            retained_source_hint(Some(6_291_459), 48_000, 2, usize::MAX),
            None
        );
        assert_eq!(
            retained_source_hint(Some(u64::MAX), 48_000, 2, usize::MAX),
            None
        );
        assert_eq!(retained_source_hint(Some(1), 0, 2, usize::MAX), None);
        assert_eq!(retained_source_hint(Some(0), 48_000, 2, usize::MAX), None);
        assert_eq!(retained_source_hint(None, 48_000, 2, usize::MAX), None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_aac_retained_split_matches_former_chunk_copy_path() {
        for rate in [16_000, 44_100, 48_000] {
            let samples = rate as usize * 2 + 13;
            let left: Vec<_> = (0..samples)
                .map(|i| 0.2 * (i as f32 * 0.05).sin())
                .collect();
            let right: Vec<_> = (0..samples)
                .map(|i| 0.2 * (i as f32 * 0.13).sin())
                .collect();
            for opts in [syom::EncodeOptions::adts(), syom::EncodeOptions::m4a()] {
                let data = Bytes::from(
                    syom::encode_with(&[&left, &right], rate, &opts.with_bitrate_bps(64_000))
                        .unwrap(),
                );
                let expected = former_retained_planes(data.clone());
                let (_, actual) = process(Reader::bytes(data), Some(3.0), None, true)
                    .unwrap()
                    .unwrap();
                assert_same_pcm(&actual, &expected);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_aac_retained_m4a_split_reserves_presentation_not_geometric_growth() {
        let samples = 48_000 * 5 + 13;
        let left: Vec<_> = (0..samples)
            .map(|i| 0.2 * (i as f32 * 0.05).sin())
            .collect();
        let right: Vec<_> = (0..samples)
            .map(|i| 0.2 * (i as f32 * 0.13).sin())
            .collect();
        let data = syom::encode_with(
            &[&left, &right],
            48_000,
            &syom::EncodeOptions::m4a().with_bitrate_bps(128_000),
        )
        .unwrap();
        let data = Bytes::from(data);
        let expected = former_retained_planes(data.clone());
        let (_, planes) = process(Reader::bytes(data), Some(6.0), None, true)
            .unwrap()
            .unwrap();
        assert_same_pcm(&planes, &expected);
        assert_eq!(planes.len(), 2);
        for plane in planes {
            let presentation = samples * 16_000 / 48_000;
            assert!((presentation - 1..=presentation).contains(&plane.len()));
            assert!(
                plane.capacity() <= presentation,
                "capacity {} for {} samples exceeds the bounded presentation hint {presentation}",
                plane.capacity(),
                plane.len()
            );
        }
    }
}
