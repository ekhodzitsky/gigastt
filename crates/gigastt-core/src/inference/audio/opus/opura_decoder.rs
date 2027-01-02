//! Decode validated single-frame packets into normalized, interleaved samples.

use anyhow::{Result, ensure};
use opura::decoder::OpusDecoder;
use opura::silk::{decoder::PcmChannels, resampler::OutputRate};

pub(super) struct FrameDecoder {
    decoder: OpusDecoder,
    samples: Vec<i16>,
}

pub(super) fn new_opus_decoder(channels: usize) -> Result<FrameDecoder> {
    let layout = match channels {
        1 => PcmChannels::Mono,
        2 => PcmChannels::Stereo,
        _ => anyhow::bail!("Opus with {channels} channels is not supported (mono/stereo only)"),
    };
    Ok(FrameDecoder {
        decoder: OpusDecoder::new(OutputRate::Khz48, layout)?,
        samples: Vec::new(),
    })
}

impl FrameDecoder {
    pub(super) fn decode(&mut self, packet: &[u8], output: &mut [f32]) -> Result<()> {
        self.samples.resize(output.len(), 0);
        let written = self.decoder.decode_into(packet, &mut self.samples)?;
        ensure!(
            written == output.len(),
            "unexpected decoded Opus sample count"
        );
        for (out, sample) in output.iter_mut().zip(&self.samples) {
            *out = f32::from(*sample) / 32768.0;
        }
        Ok(())
    }
}
