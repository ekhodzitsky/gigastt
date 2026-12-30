use anyhow::{Context, Result};
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::packet::Packet;

use super::super::aac::{AacRecv, AacSource};
use super::super::check_decode_abort;
use super::super::input::Abort;
use super::super::opus::next_demux_packet;
use super::super::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k};
use super::super::wave::{WaveRecv, WaveSource, check_budget};
use super::{ChannelSelect, PacketCodec, PacketSource, PcmSource, Source};

impl PcmSource {
    /// Decode until position reaches target or EOF. Discard the source after
    /// cancellation or decode failure.
    pub(in super::super) fn fill_to(&mut self, target: usize, abort: Abort<'_>) -> Result<()> {
        check_decode_abort(abort)?;
        while !self.eof && self.decoded_16k_total < target {
            let Some(resampler) = self.src.read(self.channel, abort)? else {
                self.eof = true;
                break;
            };
            let before = self.buf.len();
            resampler.drain_ready_into(&mut self.buf);
            self.decoded_16k_total += self.buf.len() - before;
        }
        check_decode_abort(abort)?;
        if self.eof && !self.finished {
            let before = self.buf.len();
            self.src.finish_into(&mut self.buf)?;
            self.decoded_16k_total += self.buf.len() - before;
            self.finished = true;
        }
        Ok(())
    }
}

impl Source {
    /// A successful read stages one codec block, which can yield zero PCM samples.
    fn read(
        &mut self,
        channel: ChannelSelect,
        abort: Abort<'_>,
    ) -> Result<Option<&mut ResampleTo16k>> {
        match self {
            Source::Packets(source) => source.read(channel, abort),
            Source::Wave(wave) => read_wave(wave, abort),
            Source::Aac(aac) => read_aac(aac, abort),
            #[cfg(not(feature = "legacy-webm-opus"))]
            Source::Unlace {
                stream,
                resampler,
                pending,
            } => {
                let channels = stream.channels();
                let Some(block) = stream.next_block(abort)? else {
                    return Ok(None);
                };
                match channel {
                    ChannelSelect::Mono => super::super::opus::push_mono_mix(
                        block,
                        channels,
                        block.len() / channels,
                        pending,
                    ),
                    ChannelSelect::One(k) if k < channels => {
                        pending.extend(block.chunks_exact(channels).map(|frame| frame[k]))
                    }
                    ChannelSelect::One(_) => {}
                }
                stage_opus(resampler, pending, abort)?;
                Ok(Some(resampler))
            }
        }
    }

    fn finish_into(&mut self, buf: &mut Vec<f32>) -> Result<()> {
        let resampler = match self {
            Source::Wave(wave) => &mut wave.resampler,
            Source::Aac(aac) => &mut aac.resampler,
            Source::Packets(source) => {
                if let PacketCodec::Opus { pending, .. } = &mut source.codec {
                    source.resampler.stage().append(pending);
                }
                &mut source.resampler
            }
            #[cfg(not(feature = "legacy-webm-opus"))]
            Source::Unlace {
                resampler, pending, ..
            } => {
                resampler.stage().append(pending);
                resampler
            }
        };
        resampler.finish_into(buf)
    }
}

// Only exact chunks preserve the whole-buffer FIR flush boundaries.
// The packet decoder checks cancellation per packet, Unlace per chunk.
fn stage_opus(
    resampler: &mut ResampleTo16k,
    pending: &mut Vec<f32>,
    abort: Abort<'_>,
) -> Result<()> {
    let (chunks, tail) = pending.as_chunks::<RESAMPLE_STAGING_FRAMES>();
    for chunk in chunks {
        check_decode_abort(abort)?;
        resampler.stage().extend_from_slice(chunk);
        resampler.flush_full()?;
    }
    let consumed = pending.len() - tail.len();
    pending.drain(..consumed);
    Ok(())
}

fn stage_block(resampler: &mut ResampleTo16k, samples: &[f32]) -> Result<()> {
    if !samples.is_empty() {
        resampler.stage().extend_from_slice(samples);
        resampler.flush_full()?;
    }
    Ok(())
}

fn read_wave<'a>(
    wave: &'a mut WaveSource,
    abort: Abort<'_>,
) -> Result<Option<&'a mut ResampleTo16k>> {
    check_decode_abort(abort)?;
    let WaveRecv::Block(block) = wave.recv_block()? else {
        return Ok(None);
    };
    check_decode_abort(abort)?;
    wave.source_frames += block.frames;
    check_budget(
        wave.source_frames,
        wave.sample_rate,
        wave.max_samples,
        wave.limit_secs,
    )?;
    stage_block(&mut wave.resampler, &block.samples)?;
    Ok(Some(&mut wave.resampler))
}

fn read_aac<'a>(aac: &'a mut AacSource, abort: Abort<'_>) -> Result<Option<&'a mut ResampleTo16k>> {
    check_decode_abort(abort)?;
    let block = aac.recv_block(abort)?;
    check_decode_abort(abort)?;
    let AacRecv::Block(block) = block else {
        return Ok(None);
    };
    aac.source_frames = aac
        .source_frames
        .checked_add(block.frames)
        .context("AAC sample count overflow")?;
    check_budget(
        aac.source_frames,
        aac.sample_rate,
        aac.max_samples,
        aac.limit_secs,
    )?;
    stage_block(&mut aac.resampler, &block.samples)?;
    Ok(Some(&mut aac.resampler))
}

impl PacketSource {
    fn read(
        &mut self,
        channel: ChannelSelect,
        abort: Abort<'_>,
    ) -> Result<Option<&mut ResampleTo16k>> {
        loop {
            check_decode_abort(abort)?;
            let Some(packet) = next_demux_packet(&mut *self.format, self.source_frames > 0)? else {
                return Ok(None);
            };
            if packet.track_id == self.track_id {
                self.decode(&packet, channel, abort)?;
                return Ok(Some(&mut self.resampler));
            }
        }
    }

    fn decode(&mut self, packet: &Packet, channel: ChannelSelect, abort: Abort<'_>) -> Result<()> {
        match &mut self.codec {
            PacketCodec::Native {
                decoder,
                interleaved,
            } => {
                let decoded = decoder.decode(packet).context("Decode error")?;
                check_decode_abort(abort)?;
                channel.stage_native(&decoded, interleaved, self.resampler.stage());
                self.source_frames += decoded.frames();
            }
            PacketCodec::Opus { stream, pending } => {
                self.source_frames += stream.decode_packet(&packet.data, pending)?;
                check_decode_abort(abort)?;
            }
        }
        check_budget(
            self.source_frames,
            self.sample_rate,
            self.max_samples,
            self.limit_secs,
        )?;
        match &mut self.codec {
            PacketCodec::Native { .. } => self.resampler.flush_full(),
            PacketCodec::Opus { pending, .. } => stage_opus(&mut self.resampler, pending, None),
        }
    }
}

impl ChannelSelect {
    fn stage_native(
        self,
        decoded: &GenericAudioBufferRef<'_>,
        interleaved: &mut Vec<f32>,
        stage: &mut Vec<f32>,
    ) {
        let channels = decoded.spec().channels().count();
        if channels > 1 {
            interleaved.clear();
            decoded.copy_to_vec_interleaved(interleaved);
            let frames = interleaved.chunks_exact(channels);
            match self {
                Self::Mono => {
                    for frame in frames {
                        let sum = frame.iter().fold(0.0_f32, |sum, &sample| sum + sample);
                        stage.push(sum / channels as f32);
                    }
                }
                Self::One(k) if k < channels => stage.extend(frames.map(|frame| frame[k])),
                Self::One(_) => {}
            }
        } else if matches!(self, Self::Mono | Self::One(0)) {
            // An absent channel contributes no samples, even for a mono packet.
            let offset = stage.len();
            stage.resize(offset + decoded.frames(), 0.0);
            decoded.copy_to_slice_interleaved(&mut stage[offset..]);
        }
    }
}
