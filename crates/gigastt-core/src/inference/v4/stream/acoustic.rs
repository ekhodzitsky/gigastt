//! Per-session waveform carry, pending mel frames and encoder caches.
use super::*;

fn zeros(shapes: &[&[usize]]) -> Result<Vec<Tensor>, GigasttError> {
    shapes
        .iter()
        .map(|shape| f32_tensor(shape, vec![0.0; shape.iter().product()]))
        .collect()
}

#[derive(Default)]
pub(super) struct AcousticCache {
    pub(super) wave: Vec<f32>,
    pub(super) pending: Vec<f32>,
    pub(super) position: usize,
    pub(super) cache_valid: usize,
    pub(super) front: Vec<Tensor>,
    pub(super) layers: Vec<Tensor>,
}

impl AcousticCache {
    pub(super) fn new(profile: StreamProfile) -> Result<Self, GigasttError> {
        Ok(Self {
            front: zeros(profile.front())?,
            layers: zeros(profile.layers())?,
            ..Self::default()
        })
    }

    pub(super) fn encode(
        &mut self,
        engine: &V4StreamingEngine,
        packet: &mut Packet<'_>,
        pcm: &[f32],
    ) -> Result<Option<Encoded>, GigasttError> {
        decode::check_cancel(packet.cancel)?;
        self.wave.extend_from_slice(pcm);
        let mel = self.extract(engine, packet)?;
        #[cfg(test)]
        packet.trace.new_mel.clone_from(&mel);
        let block = packet.context.mel_block();
        let ready = take_mel(&mut self.pending, mel, block, packet.final_packet);
        if ready.valid == 0 {
            return Ok(None);
        }
        #[cfg(test)]
        packet.trace.record_mel(&ready);
        let encoded = self.step(engine, packet, ready)?;
        #[cfg(test)]
        packet.trace.record_encoded(&encoded);
        let encoded = encoded.valid_prefix();
        #[cfg(test)]
        packet.trace.encoded_valid.clone_from(&encoded.data);
        Ok(Some(encoded))
    }

    fn extract(
        &mut self,
        engine: &V4StreamingEngine,
        packet: &mut Packet<'_>,
    ) -> Result<Vec<f32>, GigasttError> {
        let frames = complete_mel_frames(self.wave.len());
        if frames == 0 {
            return Ok(Vec::new());
        }
        let samples = &self.wave[..(frames - 1) * HOP + WINDOW];
        #[cfg(test)]
        packet.trace.feature_input.extend_from_slice(samples);
        let mel = (engine.mel)(samples);
        decode::check_cancel(packet.cancel)?;
        let mel = mel.map_err(inference_error)?;
        if mel.len() != MELS * frames || mel.iter().any(|v| !v.is_finite()) {
            return Err(inference_error(anyhow::anyhow!(
                "invalid v4 streaming mel tensor"
            )));
        }
        self.wave.drain(..frames * HOP);
        Ok(mel)
    }

    fn front(
        &mut self,
        engine: &V4StreamingEngine,
        packet: &mut Packet<'_>,
        ready: ReadyMel,
    ) -> Result<(Vec<Tensor>, usize, usize), GigasttError> {
        let channels = engine.profile.channels();
        let valid = ready.valid.div_ceil(4);
        let physical = ready.physical / 4;
        let mut inputs = vec![
            f32_tensor(&[1, MELS, ready.physical], ready.values)?,
            scalar(ready.valid)?,
        ];
        inputs.append(&mut self.front);
        let outputs = run_session(engine.front.as_ref(), &inputs, packet.cancel)?;
        let shape = [1, physical, channels];
        let (pre_encoded, next_front) =
            acoustic_outputs(outputs, &shape, &[valid], engine.profile.front())
                .map_err(inference_error)?;
        drop(inputs);
        self.front = next_front;
        #[cfg(test)]
        packet.trace.pre_encoded.clone_from(&pre_encoded);
        let step = vec![
            f32_tensor(&shape, pre_encoded)?,
            scalar(valid)?,
            scalar(packet.context.context_frames())?,
            scalar(self.position)?,
            scalar(self.cache_valid)?,
        ];
        Ok((step, valid, physical))
    }

    fn step(
        &mut self,
        engine: &V4StreamingEngine,
        packet: &mut Packet<'_>,
        ready: ReadyMel,
    ) -> Result<Encoded, GigasttError> {
        let (mut inputs, valid, physical) = self.front(engine, packet, ready)?;
        let channels = engine.profile.channels();
        let next_position = self.position + valid;
        let next_valid = (self.cache_valid + valid).min(V4_STREAMING_LEFT_CONTEXT_FRAMES);
        if let Some(hint) = packet.hint {
            let input = f32_tensor(&[1, 32], hint.as_vector().to_vec())?;
            #[cfg(test)]
            packet.trace.record_hint(&input)?;
            inputs.push(input);
        }
        inputs.append(&mut self.layers);
        let outputs = run_session(engine.step.as_ref(), &inputs, packet.cancel)?;
        let shape = [1, channels, physical];
        let expected = [valid, next_position, next_valid];
        let (data, layers) = acoustic_outputs(outputs, &shape, &expected, engine.profile.layers())
            .map_err(inference_error)?;
        self.layers = layers;
        self.position = next_position;
        self.cache_valid = next_valid;
        Ok(Encoded {
            data,
            physical,
            valid,
            channels,
        })
    }
}

pub(super) fn scalar(value: usize) -> Result<Tensor, GigasttError> {
    let n = i64::try_from(value).map_err(|e| inference_error(e.into()))?;
    i64_tensor(&[1], vec![n])
}
fn expect_scalar(tensor: Tensor, expected: usize) -> AnyResult<()> {
    ensure!(
        tensor.shape().dims() == [1],
        "invalid v4 streaming scalar shape"
    );
    let TensorData::I64(values) = tensor.into_data() else {
        anyhow::bail!("invalid v4 streaming scalar type");
    };
    ensure!(
        values == [i64::try_from(expected)?],
        "v4 streaming scalar mismatch"
    );
    Ok(())
}
pub(super) fn acoustic_outputs(
    outputs: Vec<Tensor>,
    shape: &[usize],
    scalars: &[usize],
    cache_shapes: &[&[usize]],
) -> AnyResult<(Vec<f32>, Vec<Tensor>)> {
    ensure!(
        outputs.len() == 1 + scalars.len() + cache_shapes.len(),
        "v4 streaming output count mismatch"
    );
    let mut outputs = outputs.into_iter();
    let output = outputs.next().context("missing v4 acoustic output")?;
    let data = f32_output(output, shape, "v4 streaming acoustic output")?;
    for &expected in scalars {
        let scalar = outputs.next().context("missing v4 streaming scalar")?;
        expect_scalar(scalar, expected)?;
    }
    let mut caches = Vec::with_capacity(cache_shapes.len());
    for (tensor, shape) in outputs.zip(cache_shapes) {
        let values = tensor.view().data().as_f32();
        ensure!(
            tensor.shape().dims() == *shape
                && values.is_some_and(|v| v.iter().all(|x| x.is_finite())),
            "invalid v4 streaming cache output"
        );
        caches.push(tensor);
    }
    Ok((data, caches))
}
pub(super) struct ReadyMel {
    pub(super) values: Vec<f32>,
    pub(super) valid: usize,
    pub(super) physical: usize,
}
pub(super) fn take_mel(
    pending: &mut Vec<f32>,
    new_mel: Vec<f32>,
    block: usize,
    final_packet: bool,
) -> ReadyMel {
    let prior = pending.len() / MELS;
    let new = new_mel.len() / MELS;
    let total = prior + new;
    let valid = if final_packet {
        total
    } else {
        total / block * block
    };
    let physical = valid.div_ceil(block) * block;
    let mut ready = Vec::with_capacity(MELS * physical);
    let mut carry = Vec::with_capacity(MELS * (total - valid));
    for m in 0..MELS {
        let combined = pending[m * prior..(m + 1) * prior]
            .iter()
            .chain(&new_mel[m * new..(m + 1) * new])
            .copied();
        ready.extend(combined.clone().take(valid));
        ready.resize(ready.len() + physical - valid, 0.0);
        carry.extend(combined.skip(valid));
    }
    *pending = carry;
    ReadyMel {
        values: ready,
        valid,
        physical,
    }
}
