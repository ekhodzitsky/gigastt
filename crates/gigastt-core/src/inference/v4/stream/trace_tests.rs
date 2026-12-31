//! Intermediate values recorded for differential streaming tests only.
use super::{Encoded, GigasttError, Tensor, acoustic::ReadyMel, inference_error};
use anyhow::Context;
#[derive(Default, Debug)]
pub(super) struct PacketTrace {
    pub(super) feature_input: Vec<f32>,
    pub(super) new_mel: Vec<f32>,
    pub(super) ready_mel: Vec<f32>,
    pub(super) padded_mel: Vec<f32>,
    pub(super) pre_encoded: Vec<f32>,
    pub(super) encoded_physical: Vec<f32>,
    pub(super) encoded_valid: Vec<f32>,
    pub(super) valid_mel: usize,
    pub(super) physical_mel: usize,
    pub(super) valid_encoded: usize,
    pub(super) physical_encoded: usize,
    pub(super) language_vector: Vec<f32>,
}

impl PacketTrace {
    pub(super) fn record_mel(&mut self, ready: &ReadyMel) {
        self.valid_mel = ready.valid;
        self.physical_mel = ready.physical;
        self.ready_mel = ready
            .values
            .chunks_exact(ready.physical)
            .flat_map(|row| row[..ready.valid].iter().copied())
            .collect();
        self.padded_mel.clone_from(&ready.values);
    }
    pub(super) fn record_encoded(&mut self, encoded: &Encoded) {
        self.encoded_physical.clone_from(&encoded.data);
        self.valid_encoded = encoded.valid;
        self.physical_encoded = encoded.physical;
    }
    pub(super) fn record_hint(&mut self, input: &Tensor) -> Result<(), GigasttError> {
        let data = input
            .view()
            .data()
            .as_f32()
            .context("conditioning tensor")
            .map_err(inference_error)?;
        self.language_vector.extend_from_slice(data);
        Ok(())
    }
}
