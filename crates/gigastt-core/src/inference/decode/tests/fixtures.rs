//! Scripted joiner outputs with blank or constant fallback scores.
use super::*;
use crate::runtime::tensor::{Shape, Tensor, TensorData};
use std::collections::VecDeque;

pub(super) struct FakeBackend {
    script: VecDeque<Vec<f32>>,
    fallback: Vec<f32>,
    blank_id: usize,
    pub(super) decoder_calls: u32,
    pub(super) joiner_calls: u32,
}

fn winner(vocab: usize, token: usize) -> Vec<f32> {
    let mut scores = vec![0.; vocab];
    scores[token] = 10.;
    scores
}

impl FakeBackend {
    pub(super) fn new(tokens: Vec<usize>, vocab: usize, blank_id: usize) -> Self {
        let rows = tokens.into_iter().map(|id| winner(vocab, id)).collect();
        Self::scripted(rows, vocab, blank_id)
    }

    pub(super) fn scripted(rows: Vec<Vec<f32>>, vocab: usize, blank_id: usize) -> Self {
        Self {
            script: rows.into(),
            ..Self::flat(winner(vocab, blank_id), blank_id)
        }
    }

    pub(super) fn flat(fallback: Vec<f32>, blank_id: usize) -> Self {
        Self {
            script: VecDeque::new(),
            fallback,
            blank_id,
            decoder_calls: 0,
            joiner_calls: 0,
        }
    }

    pub(super) fn decode(
        &mut self,
        frames: usize,
        state: &mut DecoderState,
        biaser: Option<&Biaser>,
    ) -> DecodeResult {
        self.run(
            frames,
            state,
            GreedyOptions {
                blank_id: self.blank_id,
                biaser,
                abort: None,
            },
        )
    }

    pub(super) fn abort_after(&mut self, frames: usize, limit: usize) -> DecodeResult {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let checks = AtomicUsize::new(0);
        let abort = || checks.fetch_add(1, Ordering::Relaxed) >= limit;
        let mut state = DecoderState::new(self.blank_id);
        self.run(
            frames,
            &mut state,
            GreedyOptions {
                blank_id: self.blank_id,
                biaser: None,
                abort: Some(&abort),
            },
        )
    }

    fn run(
        &mut self,
        frames: usize,
        state: &mut DecoderState,
        options: GreedyOptions<'_>,
    ) -> DecodeResult {
        let encoded = Tensor::new_checked(
            Shape::new(vec![1, ENC_DIM, frames]),
            TensorData::F32(vec![0.0; ENC_DIM * frames]),
        );
        options
            .decode(self, (&encoded.view(), frames), state)
            .unwrap()
    }
}

impl DecodeBackend for FakeBackend {
    fn decode_step(&mut self, _state: &DecoderState, out: &mut DecoderOutput) -> Result<()> {
        self.decoder_calls += 1;
        for field in [&mut out.dec_data, &mut out.new_h, &mut out.new_c] {
            field.resize(PRED_HIDDEN, 0.0);
            field.fill(0.0);
        }
        Ok(())
    }

    fn joiner_step(
        &mut self,
        _frame: &[f32],
        _prediction: &[f32],
        logits: &mut Vec<f32>,
    ) -> Result<()> {
        self.joiner_calls += 1;
        logits.clone_from(self.script.pop_front().as_ref().unwrap_or(&self.fallback));
        Ok(())
    }
}

pub(super) fn blank_leading_logits() -> Vec<f32> {
    let mut logits = vec![0.0; 5];
    logits[4] = 3.0; // blank
    logits[1] = 1.0; // first token of the hotword
    logits[2] = 1.5; // its continuation
    logits
}

pub(super) fn ab_script() -> Vec<Vec<f32>> {
    vec![vec![0.0, 2.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 100.0]]
}

pub(super) fn example_frame(t: usize) -> Vec<f32> {
    let encoded = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut frame = vec![0.0; 2];
    extract_encoder_frame(&encoded, 3, t, &mut frame);
    frame
}
