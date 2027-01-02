//! Capture the exact predictor and joiner calls for the differential tests.
use super::Prediction;

#[derive(Debug, Default, Clone)]
pub(in crate::inference::v4) struct Trace {
    pub predictor_inputs: Vec<[usize; 2]>,
    pub joint_inputs: Vec<[usize; 4]>,
    pub prediction: Vec<f32>,
    pub h: Vec<f32>,
    pub c: Vec<f32>,
    pub log_probs: Vec<f32>,
}

impl Trace {
    pub(super) fn predict(&mut self, label: usize, pos: usize, p: &Prediction) {
        self.predictor_inputs.push([label, pos]);
        self.prediction.extend_from_slice(&p.values);
        self.h.extend_from_slice(&p.h);
        self.c.extend_from_slice(&p.c);
    }

    pub(super) fn join(&mut self, input: [usize; 4], scores: &[f32]) {
        self.joint_inputs.push(input);
        self.log_probs.extend_from_slice(scores);
    }
}
