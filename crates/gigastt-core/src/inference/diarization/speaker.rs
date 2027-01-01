//! WeSpeaker's established fbank/CMVN frontend with gigastt's CPU runtime.
use std::path::Path;

use polyvoice::features::{FbankConfig, FbankExtractor, FbankWorkspace};
use polyvoice::{Embedder, EmbedderError};

use crate::inference::pool::Pool;
use crate::runtime::{RuntimeSession, Shape, Tensor, TensorData, speaker_sessions};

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
        let pool_size = polyvoice::onnx::resolve_session_pool_size(pool_size);
        let threads = polyvoice::onnx::resolve_intra_threads(pool_size);
        let sessions = speaker_sessions(path, pool_size, threads)?;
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
        let mut data = Vec::new();
        let shape = self
            .fbank
            .prepare_embedding_into(samples, &mut data, &mut FbankWorkspace::default())
            .map_err(failed)?;
        Tensor::new(Shape::new(shape.to_vec()), TensorData::F32(data)).map_err(failed)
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
