//! WeSpeaker's established fbank/CMVN frontend with gigastt's CPU runtime.
use std::path::Path;

use polyvoice::features::{FbankConfig, FbankExtractor, apply_cmvn};
use polyvoice::{Embedder, EmbedderError};

use crate::inference::pool::Pool;
use crate::runtime::{RuntimeSession, Shape, Tensor, TensorData, speaker_runtime};

use super::SPEAKER_EMBEDDING_DIM;

pub(crate) struct SpeakerEmbedder {
    sessions: Pool<Box<dyn RuntimeSession>>,
    fbank: FbankExtractor,
}

fn failed(error: impl std::fmt::Display) -> EmbedderError {
    EmbedderError::InferenceFailed {
        detail: error.to_string(),
    }
}

impl SpeakerEmbedder {
    pub(super) fn load(path: &Path, pool_size: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(pool_size > 0, "speaker pool size must be positive");
        // Preserve the pre-tract CPU budget and its existing environment knobs.
        // CPU selection and idle-worker policy live at the runtime seam.
        let pool_size = polyvoice::onnx::resolve_session_pool_size(pool_size);
        let runtime = speaker_runtime(polyvoice::onnx::resolve_intra_threads(pool_size))?;
        let sessions = (0..pool_size)
            .map(|_| runtime.load_session(path, true))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_sessions(sessions))
    }

    fn from_sessions(sessions: Vec<Box<dyn RuntimeSession>>) -> Self {
        Self {
            sessions: Pool::new(sessions),
            // Freeze the model's frontend contract across dependency updates.
            fbank: FbankExtractor::new(FbankConfig {
                sample_rate: 16000,
                n_fft: 512,
                win_length: 400,
                hop_length: 160,
                n_mels: 80,
                f_min: 20.0,
                f_max: 7600.0,
                pre_emphasis: 0.97,
            }),
        }
    }

    fn input_tensor(&self, samples: &[f32]) -> Result<Tensor, EmbedderError> {
        let padded;
        let samples = if samples.len() < self.fbank.config.win_length {
            padded = {
                let mut data = vec![0.0; self.fbank.config.win_length];
                data[..samples.len()].copy_from_slice(samples);
                data
            };
            &padded
        } else {
            samples
        };
        let frames = self.fbank.extract(samples).map_err(failed)?;
        if frames.is_empty() {
            return Err(EmbedderError::AudioTooShort {
                actual_secs: samples.len() as f32 / 16000.0,
                min_secs: self.fbank.config.win_length as f32 / 16000.0,
            });
        }
        let frames = apply_cmvn(&frames);
        Tensor::new(
            Shape::new(vec![1, frames.len(), self.fbank.config.n_mels]),
            TensorData::F32(frames.into_iter().flatten().collect()),
        )
        .map_err(failed)
    }
}

impl Embedder for SpeakerEmbedder {
    fn dim(&self) -> usize {
        SPEAKER_EMBEDDING_DIM
    }

    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        // Hold the slot through preprocessing too, bounding concurrent work.
        let session = self.sessions.checkout_blocking().map_err(failed)?;
        let input = self.input_tensor(samples)?;
        let outputs = session.run(&[input]).map_err(failed)?;
        let output = outputs
            .into_iter()
            .next()
            .ok_or_else(|| failed("speaker model produced no outputs"))?;
        let TensorData::F32(mut embedding) = output.into_data() else {
            return Err(failed("speaker model output must be f32"));
        };
        if embedding.len() != self.dim() {
            return Err(EmbedderError::DimMismatch {
                expected: self.dim(),
                actual: embedding.len(),
            });
        }
        // Preserve polyvoice's silence behavior: a non-finite raw norm is
        // normalized to the zero vector before clustering.
        polyvoice::utils::l2_normalize(&mut embedding);
        Ok(embedding)
    }
}

#[cfg(test)]
mod tests;
