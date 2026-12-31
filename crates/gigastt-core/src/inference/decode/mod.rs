//! RNN-T greedy decoding shared by the GigaAM v3 rnnt and e2e_rnnt heads.

use anyhow::{Context, Result};

use crate::runtime::{session::RuntimeSession, tensor::TensorView};

mod backend;
use super::bias::{BiasState, Biaser};
use super::{DecoderState, PRED_HIDDEN};
use backend::{DecodeBackend, RuntimeBackend};

const MAX_TOKENS_PER_STEP: usize = 10;

/// How many times per encoder frame hotword biasing may overturn the model's
/// own greedy pick.
///
/// Emitting a non-blank token does not advance the frame, so without a cap a
/// boosted continuation keeps outrunning blank on the same 40 ms slot and the
/// decoder spends its whole [`MAX_TOKENS_PER_STEP`] budget stuttering one
/// hotword prefix. The prefix state survives across frames, so one flip per
/// frame still lets a phrase complete — at the pace speech is actually spoken,
/// which is slower than one token per frame.
const MAX_BIAS_OVERRIDES_PER_STEP: usize = 1;
const ENC_DIM: usize = 768;
/// Number of consecutive blank frames to trigger endpointing (~600ms at 40ms/frame).
/// This is the streaming endpoint signal only when no VAD is attached; with a
/// VAD, `process_chunk` ignores it and the VAD's `min_silence_ms` owns endpointing.
#[cfg(test)]
pub(crate) const ENDPOINT_BLANK_THRESHOLD: usize = 15;

/// Token emitted by the decoder with metadata.
#[derive(Debug, Clone)]
pub(crate) struct TokenInfo {
    pub token_id: usize,
    pub frame_index: usize,
    pub confidence: f32,
}

/// Result of greedy decode: tokens + endpointing signal.
#[derive(Debug)]
pub(crate) struct DecodeResult {
    pub tokens: Vec<TokenInfo>,
    pub endpoint_detected: bool,
}

/// Extract encoder frame `t` from channels-first layout [1, ENC_DIM, enc_len].
///
/// Element [0, ch, t] is at index `ch * enc_len + t`.
pub(crate) fn extract_encoder_frame(
    encoded: &[f32],
    encoded_len: usize,
    t: usize,
    enc_frame: &mut [f32],
) {
    for ch in 0..enc_frame.len() {
        enc_frame[ch] = encoded[ch * encoded_len + t];
    }
}

/// Argmax over logits, returning the index of the largest value.
///
/// Returns `blank_id` if logits is empty.
pub(crate) fn argmax(logits: &[f32], blank_id: usize) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_i, a), (_j, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
        .unwrap_or(blank_id)
}

#[cfg(test)]
thread_local! {
    pub(super) static CONFIDENCE_NORMALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Softmax probability assigned by the original model logits.
/// Zero for an empty buffer or a token beyond it.
pub(crate) fn token_confidence(logits: &[f32], token: usize) -> f32 {
    #[cfg(test)]
    CONFIDENCE_NORMALIZATIONS.with(|count| count.set(count.get() + 1));
    let Some(&logit) = logits.get(token) else {
        return 0.0;
    };
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
    (logit - max_logit).exp() / sum_exp
}

/// Argmax with softmax confidence score.
///
/// Returns `(token_id, confidence)` where confidence is the softmax probability.
#[cfg(test)]
pub(crate) fn argmax_with_confidence(logits: &[f32], blank_id: usize) -> (usize, f32) {
    if logits.is_empty() {
        return (blank_id, 0.0);
    }
    let token = argmax(logits, blank_id);
    (token, token_confidence(logits, token))
}

/// Decoder call result — owned, reusable buffers for caching across frames.
///
/// During blank runs, decoder inputs (prev_token, h, c) are unchanged, so the
/// output is deterministic and the buffers are reused (read-only) without
/// re-calling the decoder. On a non-blank token the decoder runs again and
/// copies directly into these buffers on ORT, avoiding intermediate owned
/// output tensors. Buffer capacity is retained for this decode invocation;
/// runtime input wrappers and native inference allocations still remain.
/// Other backends may use the compatibility path through owned outputs.
#[derive(Default)]
struct DecoderOutput {
    /// Decoder output vector [PRED_HIDDEN].
    dec_data: Vec<f32>,
    /// New LSTM hidden state [PRED_HIDDEN] — committed only on non-blank token.
    new_h: Vec<f32>,
    /// New LSTM cell state [PRED_HIDDEN] — committed only on non-blank token.
    new_c: Vec<f32>,
}

/// Per-window label selection and cancellation policy.
pub(super) struct GreedyOptions<'a> {
    pub(super) blank_id: usize,
    pub(super) biaser: Option<&'a Biaser>,
    pub(super) abort: Option<&'a (dyn Fn() -> bool + Sync)>,
}

/// Decode channels-first encoder output [1, 768, frames], updating the LSTM state.
pub(super) fn greedy_decode(
    sessions: (&dyn RuntimeSession, &dyn RuntimeSession),
    encoded: (&TensorView<'_>, usize),
    state: &mut DecoderState,
    options: GreedyOptions<'_>,
) -> Result<DecodeResult> {
    options.decode(&mut RuntimeBackend::new(sessions), encoded, state)
}

impl GreedyOptions<'_> {
    fn decode(
        self,
        backend: &mut impl DecodeBackend,
        (encoded, encoded_len): (&TensorView<'_>, usize),
        state: &mut DecoderState,
    ) -> Result<DecodeResult> {
        let encoded = encoded
            .data()
            .as_f32()
            .context("encoder output must be f32")?;
        anyhow::ensure!(
            encoded.len() >= ENC_DIM * encoded_len,
            "Encoder output size mismatch: got {}, expected >= {}",
            encoded.len(),
            ENC_DIM * encoded_len
        );

        let mut window = GreedyWindow::new(self, state);
        let mut frame = vec![0.0; ENC_DIM];
        for t in 0..encoded_len {
            extract_encoder_frame(encoded, encoded_len, t, &mut frame);
            if window.decode_frame(backend, &frame, t)?.is_break() {
                break;
            }
        }

        tracing::debug!(
            decoder_calls = window.decoder_calls,
            joiner_calls = window.joiner_calls,
            skipped_decoder_calls = window.skipped_decoder_calls,
            encoded_len,
            "decode_loop_stats"
        );
        Ok(window.result)
    }
}

struct GreedyWindow<'a> {
    state: &'a mut DecoderState,
    options: GreedyOptions<'a>,
    result: DecodeResult,
    prediction: DecoderOutput,
    in_blank_run: bool,
    logits: Vec<f32>,
    biased_logits: Vec<f32>,
    bias_state: Option<BiasState>,
    decoder_calls: u32,
    joiner_calls: u32,
    skipped_decoder_calls: u32,
}

impl<'a> GreedyWindow<'a> {
    fn new(options: GreedyOptions<'a>, state: &'a mut DecoderState) -> Self {
        Self {
            state,
            bias_state: options.biaser.map(Biaser::new_state),
            options,
            result: DecodeResult {
                tokens: Vec::new(),
                endpoint_detected: false,
            },
            prediction: DecoderOutput::default(),
            in_blank_run: false,
            logits: Vec::new(),
            biased_logits: Vec::new(),
            decoder_calls: 0,
            joiner_calls: 0,
            skipped_decoder_calls: 0,
        }
    }

    fn decode_frame(
        &mut self,
        backend: &mut impl DecodeBackend,
        frame: &[f32],
        frame_index: usize,
    ) -> Result<std::ops::ControlFlow<()>> {
        let mut emitted = 0;
        let mut overrides = 0;
        loop {
            // Never interrupt a runtime call. The engine publishes the decoded prefix.
            if self.options.abort.is_some_and(|abort| abort()) {
                self.result.endpoint_detected = false;
                return Ok(std::ops::ControlFlow::Break(()));
            }
            self.predict(backend, frame)?;
            let token = self.select_token(&mut overrides);
            self.in_blank_run = token == self.options.blank_id;
            if self.in_blank_run {
                self.state.consecutive_blanks += 1;
                if self.state.consecutive_blanks >= self.state.endpoint_blank_threshold
                    && !self.result.tokens.is_empty()
                {
                    self.result.endpoint_detected = true;
                }
                break;
            }

            // A non-blank after the cap still signals speech. Only a trailing
            // blank run can finish the window.
            self.result.endpoint_detected = false;
            self.state.consecutive_blanks = 0;
            if emitted >= MAX_TOKENS_PER_STEP {
                break;
            }
            self.emit(token, frame_index)?;
            emitted += 1;
        }
        Ok(std::ops::ControlFlow::Continue(()))
    }

    fn predict(&mut self, backend: &mut impl DecodeBackend, frame: &[f32]) -> Result<()> {
        // Blank leaves the prediction inputs unchanged. Only a completed
        // joiner call can start a blank run, so the cached prediction is valid.
        if self.in_blank_run {
            self.skipped_decoder_calls += 1;
        } else {
            self.decoder_calls += 1;
            backend.decode_step(self.state, &mut self.prediction)?;
        }
        self.joiner_calls += 1;
        backend.joiner_step(frame, &self.prediction.dec_data, &mut self.logits)
    }

    /// Boost only a copy so confidence reflects the model's original logits.
    fn select_token(&mut self, overrides: &mut usize) -> usize {
        let blank_id = self.options.blank_id;
        let original = argmax(&self.logits, blank_id);
        if let (Some(biaser), Some(state)) = (self.options.biaser, &self.bias_state)
            && *overrides < MAX_BIAS_OVERRIDES_PER_STEP
        {
            self.biased_logits.clone_from(&self.logits);
            biaser.boost_logits(state, &mut self.biased_logits);
            let boosted = argmax(&self.biased_logits, blank_id);
            if boosted != original {
                *overrides += 1;
            }
            return boosted;
        }
        original
    }

    fn emit(&mut self, token: usize, frame_index: usize) -> Result<()> {
        self.state.prev_token = token as i64;
        let out = &self.prediction;
        if out.new_h.len() != PRED_HIDDEN || out.new_c.len() != PRED_HIDDEN {
            anyhow::bail!(
                "Unexpected decoder state shape: h={}, c={}, expected {}",
                out.new_h.len(),
                out.new_c.len(),
                PRED_HIDDEN
            );
        }
        self.state.h.copy_from_slice(&out.new_h);
        self.state.c.copy_from_slice(&out.new_c);
        if let (Some(biaser), Some(state)) = (self.options.biaser, &mut self.bias_state) {
            biaser.advance(state, token);
        }
        self.result.tokens.push(TokenInfo {
            token_id: token,
            frame_index,
            confidence: token_confidence(&self.logits, token),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests;
