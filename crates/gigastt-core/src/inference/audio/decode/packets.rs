//! Shared Symphonia packet cadence for split PCM and streaming correlation.

use anyhow::{Context, Result};
use symphonia::core::{
    audio::GenericAudioBufferRef,
    codecs::audio::{AudioDecoder, AudioDecoderOptions},
    formats::FormatReader,
};

use super::super::input::Abort;
use super::super::opus::next_demux_packet;
use super::super::resample::{ResampleTo16k, SampleRate};
use super::super::{audio_too_long_err, check_decode_abort};
use super::{AudioTrack, DualMonoDetector};

/// Count frames at the source rate even though the planes hold 16 kHz output.
pub(super) struct Packets {
    decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    sample_rate: u32,
    max_samples: usize,
    limit_secs: f64,
    planes: Vec<ResampleTo16k>,
    source_frames: usize,
}

impl Packets {
    pub(super) fn new(
        (track, params, sample_rate, channels): AudioTrack<'_>,
        (max_samples, limit_secs): (usize, f64),
        hint: Option<usize>,
    ) -> Result<Self> {
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .context("Unsupported audio codec")?;
        let planes = (0..channels)
            .map(|_| ResampleTo16k::new(SampleRate(sample_rate), hint))
            .collect();
        Ok(Self {
            decoder,
            track_id: track.id,
            sample_rate,
            max_samples,
            limit_secs,
            planes,
            source_frames: 0,
        })
    }

    pub(super) fn read(
        mut self,
        format: &mut dyn FormatReader,
        abort: Abort<'_>,
        mut detector: Option<&mut DualMonoDetector>,
    ) -> Result<(usize, Vec<ResampleTo16k>)> {
        let mut interleaved = Vec::new();
        let mut ready = [Vec::new(), Vec::new()];
        loop {
            check_decode_abort(abort)?;
            let Some(packet) = next_demux_packet(format, self.source_frames > 0)? else {
                break;
            };
            if packet.track_id != self.track_id {
                continue;
            }
            let decoded = self.decoder.decode(&packet).context("Decode error")?;
            check_decode_abort(abort)?;
            let count = decoded.spec().channels().count();
            if detector.is_some() {
                // Stop correlating if the stream drops to mono.
                if count < 2 {
                    break;
                }
            } else if count > self.planes.len() {
                // Channels appearing mid-stream have no length hint.
                self.planes.resize_with(count, || {
                    ResampleTo16k::new(SampleRate(self.sample_rate), None)
                });
            }
            stage(&decoded, &mut self.planes, &mut interleaved);
            if !self.planes.is_empty() {
                self.source_frames += decoded.frames();
            }
            self.flush(abort, detector.as_deref_mut(), &mut ready)?;
        }
        Ok((self.source_frames, self.planes))
    }

    fn flush(
        &mut self,
        abort: Abort<'_>,
        detector: Option<&mut DualMonoDetector>,
        ready: &mut [Vec<f32>; 2],
    ) -> Result<()> {
        if self.source_frames > self.max_samples {
            return Err(audio_too_long_err(
                self.source_frames,
                self.sample_rate,
                self.limit_secs,
            ));
        }
        for (index, plane) in self.planes.iter_mut().enumerate() {
            check_decode_abort(abort)?;
            plane.flush_full()?;
            if detector.is_some() {
                plane.drain_ready_into(&mut ready[index]);
            }
        }
        if let Some(detector) = detector {
            detector.push(&ready[0], &ready[1]);
            ready[0].clear();
            ready[1].clear();
        }
        Ok(())
    }
}

fn stage(
    decoded: &GenericAudioBufferRef<'_>,
    planes: &mut [ResampleTo16k],
    interleaved: &mut Vec<f32>,
) {
    let count = decoded.spec().channels().count();
    if count > 1 {
        interleaved.clear();
        decoded.copy_to_vec_interleaved(interleaved);
        // A scan keeps only the first two channels, even if more appear.
        for (index, plane) in planes.iter_mut().take(count).enumerate() {
            let stage = plane.stage();
            for frame in 0..decoded.frames() {
                stage.push(interleaved[frame * count + index]);
            }
        }
    } else if let Some(first) = planes.first_mut() {
        let stage = first.stage();
        let offset = stage.len();
        stage.resize(offset + decoded.frames(), 0.0);
        decoded.copy_to_slice_interleaved(&mut stage[offset..]);
    }
}
