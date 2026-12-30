//! Reusable prediction and joiner inputs for a single RNN-T decode.
use super::{DecoderOutput, DecoderState, ENC_DIM, PRED_HIDDEN};
use crate::runtime::{
    session::RuntimeSession,
    tensor::{Shape, Tensor, TensorData},
};
use anyhow::{Context, Result};

/// Separates runtime calls from frame iteration so a scripted backend can drive tests.
pub(super) trait DecodeBackend {
    fn decode_step(&mut self, state: &DecoderState, out: &mut DecoderOutput) -> Result<()>;
    fn joiner_step(
        &mut self,
        frame: &[f32],
        prediction: &[f32],
        logits: &mut Vec<f32>,
    ) -> Result<()>;
}

pub(super) struct RuntimeBackend<'a> {
    decoder: &'a dyn RuntimeSession,
    joiner: &'a dyn RuntimeSession,
    decoder_inputs: Vec<Tensor>,
    joiner_inputs: Vec<Tensor>,
}

impl<'a> RuntimeBackend<'a> {
    pub(super) fn new((decoder, joiner): (&'a dyn RuntimeSession, &'a dyn RuntimeSession)) -> Self {
        let state = || {
            Tensor::new_checked(
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                TensorData::F32(vec![0.0; PRED_HIDDEN]),
            )
        };
        let column =
            |dim| Tensor::new_checked(Shape::new(vec![1, dim, 1]), TensorData::F32(vec![0.0; dim]));
        Self {
            decoder,
            joiner,
            decoder_inputs: vec![
                Tensor::new_checked(Shape::new(vec![1, 1]), TensorData::I64(vec![0])),
                state(),
                state(),
            ],
            joiner_inputs: vec![column(ENC_DIM), column(PRED_HIDDEN)],
        }
    }
}

impl DecodeBackend for RuntimeBackend<'_> {
    fn decode_step(&mut self, state: &DecoderState, out: &mut DecoderOutput) -> Result<()> {
        self.decoder_inputs[0]
            .as_i64_mut()
            .context("decoder prev_token tensor is not i64")?[0] = state.prev_token;
        self.decoder_inputs[1]
            .as_f32_mut()
            .context("decoder h tensor is not f32")?
            .copy_from_slice(&state.h);
        self.decoder_inputs[2]
            .as_f32_mut()
            .context("decoder c tensor is not f32")?
            .copy_from_slice(&state.c);

        self.decoder
            .run_f32_into(
                &self.decoder_inputs,
                &mut [&mut out.dec_data, &mut out.new_h, &mut out.new_c],
            )
            .context("Decoder inference failed")?;
        Ok(())
    }

    fn joiner_step(
        &mut self,
        frame: &[f32],
        prediction: &[f32],
        logits: &mut Vec<f32>,
    ) -> Result<()> {
        self.joiner_inputs[0]
            .as_f32_mut()
            .context("joiner enc_frame tensor is not f32")?
            .copy_from_slice(frame);
        self.joiner_inputs[1]
            .as_f32_mut()
            .context("joiner dec_data tensor is not f32")?
            .copy_from_slice(prediction);
        self.joiner
            .run_f32_into(&self.joiner_inputs, &mut [logits])
            .context("Joiner inference failed")?;
        Ok(())
    }
}
