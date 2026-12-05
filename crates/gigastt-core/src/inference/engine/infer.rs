//! `impl Engine` methods — split out of the former god-file.
use super::*;
use crate::runtime::{RuntimeError, tensor::Tensor};

/// A successfully decoded non-blank label lies outside the physical window.
#[derive(Debug, thiserror::Error)]
#[error("padded inference emitted token at local frame {frame} outside physical limit {limit}")]
pub(super) struct SyntheticTailToken {
    frame: usize,
    limit: usize,
}

pub(super) fn check_token_frame_limit(
    tokens: &[decode::TokenInfo],
    limit: Option<usize>,
) -> anyhow::Result<()> {
    if let Some(limit) = limit
        && let Some(token) = tokens.iter().find(|token| token.frame_index >= limit)
    {
        return Err(SyntheticTailToken {
            frame: token.frame_index,
            limit,
        }
        .into());
    }
    Ok(())
}
/// Legacy CTC exports return row-major logits and the valid prefix length.
/// Validate that contract before either CTC decoder interprets the tensor.
fn ctc_encoder_outputs(outputs: &[Tensor], vocab: usize) -> Result<(&[f32], usize), RuntimeError> {
    let [logits, length, ..] = outputs else {
        return Err(RuntimeError::InferenceFailed(
            "CTC encoder must return logits and valid frame length".into(),
        ));
    };
    let shape = logits.shape();
    let frames = shape.dims().get(1).copied().unwrap_or_default();
    if shape.dims() != [1, frames, vocab] {
        return Err(RuntimeError::InvalidShape {
            expected: Shape::new(vec![1, frames, vocab]),
            got: shape.clone(),
        });
    }
    let data = logits
        .view()
        .data()
        .as_f32()
        .ok_or_else(|| RuntimeError::UnsupportedElementType(logits.element_type()))?;
    let elements = frames.checked_mul(vocab).ok_or_else(|| {
        RuntimeError::InferenceFailed("CTC logits element count exceeds addressable size".into())
    })?;
    if data.len() != elements {
        return Err(RuntimeError::DataLengthMismatch {
            expected: elements,
            got: data.len(),
        });
    }
    // The published exporters use [batch]. A scalar still describes a single
    // valid length unambiguously because the only supported batch size is one.
    if !matches!(length.shape().dims(), [] | [1]) {
        return Err(RuntimeError::InvalidShape {
            expected: Shape::new(vec![1]),
            got: length.shape().clone(),
        });
    }
    let reported = match length.view().data() {
        TensorDataView::I32(values) => values.first().copied().map(i64::from),
        TensorDataView::I64(values) => values.first().copied(),
        _ => return Err(RuntimeError::UnsupportedElementType(length.element_type())),
    }
    .ok_or(RuntimeError::DataLengthMismatch {
        expected: 1,
        got: 0,
    })?;
    let valid = usize::try_from(reported)
        .ok()
        .filter(|&value| value <= frames)
        .ok_or_else(|| {
            RuntimeError::InferenceFailed(format!(
                "CTC valid frame length {reported} is outside 0..={frames}"
            ))
        })?;
    Ok((data, valid))
}

impl Engine {
    /// Run encoder + decode. `low_latency` selects the streaming encoder path
    /// ([`RuntimeSession::run_low_latency`]) so ANE can pad underfilled short
    /// windows; file mode keeps the calibrated 0.5 fill floor. `biaser` is the
    /// effective per-call hotword biaser (boot, request override, or off).
    #[allow(clippy::too_many_arguments)] // encoder/decode call site; bundle later if it grows again
    pub(crate) fn run_inference(
        &self,
        triplet: &mut SessionTriplet,
        features: &[f32],
        num_frames: usize,
        decoder_state: &mut DecoderState,
        frame_offset: usize,
        low_latency: bool,
        biaser: Option<&bias::Biaser>,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> anyhow::Result<(Vec<WordInfo>, bool)> {
        self.run_inference_with_token_limit(
            triplet,
            features,
            num_frames,
            decoder_state,
            frame_offset,
            low_latency,
            biaser,
            abort,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)] // encoder/decode call site; bundle later if it grows again
    pub(super) fn run_inference_with_token_limit(
        &self,
        triplet: &mut SessionTriplet,
        features: &[f32],
        num_frames: usize,
        decoder_state: &mut DecoderState,
        frame_offset: usize,
        low_latency: bool,
        biaser: Option<&bias::Biaser>,
        abort: Option<&(dyn Fn() -> bool + Sync)>,
        token_frame_limit: Option<usize>,
    ) -> anyhow::Result<(Vec<WordInfo>, bool)> {
        if abort.is_some_and(|abort| abort()) {
            return Ok((Vec::new(), false));
        }
        // Reuse the encoder input tensors: resize the signal tensor to the
        // current frame count and overwrite both buffers in place.
        triplet.encoder_inputs[0].resize_to(Shape::new(vec![1, N_MELS, num_frames]));
        triplet.encoder_inputs[0]
            .as_f32_mut()
            .context("encoder signal tensor is not f32")?
            .copy_from_slice(features);
        triplet.encoder_inputs[1]
            .as_i64_mut()
            .context("encoder length tensor is not i64")?[0] = num_frames as i64;

        #[cfg(test)]
        super::live_probe::begin_stage();
        let enc_start = std::time::Instant::now();
        let encoder_outputs = if low_latency {
            triplet
                .encoder
                .run_low_latency(&triplet.encoder_inputs)
                .context("Encoder inference failed")?
        } else {
            triplet
                .encoder
                .run(&triplet.encoder_inputs)
                .context("Encoder inference failed")?
        };
        #[cfg(test)]
        super::live_probe::stage("encoder", enc_start.elapsed());
        tracing::info!(
            elapsed_ms = enc_start.elapsed().as_millis() as u64,
            "encoder_inference"
        );

        // CTC head: the single encoder emits per-frame class log-probs
        // (`[1, T', V]`, row-major, using the pack vocabulary). Decode them
        // directly — there is no prediction network / joiner, so we return
        // before the RNN-T block
        // borrows `encoder_outputs` for the decode loop.
        //
        // A glossary switches the decode to a prefix beam, which is the only
        // form that can act on one: a per-frame argmax has no continuation
        // state to steer. Without hotwords the greedy path runs untouched, so
        // output for everyone else is byte-for-byte what it was.
        if self.variant.is_ctc() {
            let (log_probs, enc_len) =
                ctc_encoder_outputs(&encoder_outputs, self.tokenizer.vocab_size())?;
            tracing::debug!("Encoder output: {} frames", enc_len);
            let tokens = match biaser {
                Some(b) => ctc::ctc_prefix_beam_decode_with_abort(
                    log_probs,
                    enc_len,
                    self.tokenizer.vocab_size(),
                    self.tokenizer.blank_id(),
                    b,
                    abort,
                ),
                None => ctc::ctc_greedy_decode_with_abort(
                    log_probs,
                    enc_len,
                    self.tokenizer.vocab_size(),
                    self.tokenizer.blank_id(),
                    abort,
                ),
            };
            let words = ctc::ctc_tokens_to_words(&self.tokenizer, &tokens, frame_offset);
            return Ok((words, false)); // CTC has no endpoint signal
        }

        let enc_len = match encoder_outputs[1].view().data() {
            TensorDataView::I32(v) => usize::try_from(v[0]).context("Negative encoder length")?,
            TensorDataView::I64(v) => usize::try_from(v[0]).context("Negative encoder length")?,
            _ => anyhow::bail!("Unexpected encoder length tensor type"),
        };

        tracing::debug!("Encoder output: {} frames", enc_len);

        // RNN-T greedy decode — the encoder output is borrowed for the decode loop.
        #[cfg(test)]
        super::live_probe::begin_stage();
        let dec_start = std::time::Instant::now();
        let decoder = triplet
            .decoder
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("RNN-T decoder session missing for a non-CTC head"))?;
        let joiner = triplet
            .joiner
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("RNN-T joiner session missing for a non-CTC head"))?;
        let result = decode::greedy_decode(
            decoder,
            joiner,
            &encoder_outputs[0].view(),
            enc_len,
            self.tokenizer.blank_id(),
            decoder_state,
            biaser,
            abort,
        )?;
        #[cfg(test)]
        super::live_probe::stage("decode", dec_start.elapsed());
        tracing::info!(
            elapsed_ms = dec_start.elapsed().as_millis() as u64,
            "greedy_decode"
        );

        // Validate raw non-blank labels, including punctuation/separators,
        // before their text is grouped into words. Do not trim a partial word.
        check_token_frame_limit(&result.tokens, token_frame_limit)?;

        // Convert token infos to words with timestamps
        let words = self.tokens_to_words(&result.tokens, frame_offset);

        tracing::info!(
            tokens = result.tokens.len(),
            words = words.len(),
            duration_ms = dec_start.elapsed().as_millis() as u64,
            "Decoded tokens"
        );

        #[cfg(feature = "__internals")]
        tracing::debug!(frame_offset, num_frames, low_latency, tokens = ?result.tokens,
            raw_words = ?words, endpoint = result.endpoint_detected,
            "rnnt_before_word_filter");

        Ok((words, result.endpoint_detected))
    }

    /// Convert decoded tokens into words with timestamps and confidence.
    pub(crate) fn tokens_to_words(
        &self,
        tokens: &[decode::TokenInfo],
        frame_offset: usize,
    ) -> Vec<WordInfo> {
        TokenFormatter::tokens_to_words(&self.tokenizer, tokens, frame_offset)
    }
}
