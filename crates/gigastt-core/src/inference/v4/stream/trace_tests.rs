//! Model-backed oracle state kept out of the production session.
use super::*;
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

impl HeadState {
    pub(super) fn greedy(&self) -> &GreedyState {
        match &self.decoder {
            StreamDecoder::Rnnt(state) => state,
            StreamDecoder::Ctc(_) => panic!("expected RNNT oracle state"),
        }
    }
}
