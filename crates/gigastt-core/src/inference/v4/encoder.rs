//! Acoustic output shared by full-context and streaming v4 decoders.
use super::{
    LanguageHint, V4FrameGrid,
    engine::inference_error,
    session::{f32_output, f32_tensor, i64_tensor, run_session},
};
use crate::runtime::{RuntimeSession, Tensor, TensorData};
use crate::{error::GigasttError, inference::N_MELS};
use anyhow::{Context, Result as AnyResult, anyhow, ensure};
use std::sync::atomic::AtomicBool;

pub(super) struct Encoded {
    pub(super) data: Vec<f32>,
    pub(super) physical: usize,
    pub(super) valid: usize,
    pub(super) channels: usize,
}
impl Encoded {
    pub(super) fn from_profile_outputs(
        outputs: Vec<Tensor>,
        grid: &V4FrameGrid,
        channels: usize,
    ) -> AnyResult<Self> {
        let [values, length]: [Tensor; 2] = outputs
            .try_into()
            .map_err(|_| anyhow!("expected two v4 encoder outputs"))?;
        let physical = grid.encoder_frames();
        let data = f32_output(values, &[1, channels, physical], "v4 encoder")?;
        ensure!(
            length.shape().dims() == [1],
            "unexpected v4 encoded length shape"
        );
        let TensorData::I64(length) = length.into_data() else {
            anyhow::bail!("unexpected v4 encoded length type");
        };
        let valid = usize::try_from(length[0]).context("negative v4 encoded length")?;
        ensure!(
            valid == grid.valid_encoder_frames() && 0 < valid && valid <= physical,
            "v4 encoded valid length mismatch"
        );
        Ok(Self {
            data,
            physical,
            valid,
            channels,
        })
    }

    /// Drop padded frames per channel before either streaming decoder runs.
    pub(super) fn valid_prefix(mut self) -> Self {
        if self.physical != self.valid {
            self.data = self
                .data
                .chunks_exact(self.physical)
                .flat_map(|channel| channel[..self.valid].iter().copied())
                .collect();
            self.physical = self.valid;
        }
        self
    }
}

pub(super) const CHANNELS: usize = 768;
pub(super) const MULTILINGUAL_CHANNELS: usize = 1024;

pub(super) enum Encoder<'a> {
    Bilingual(&'a dyn RuntimeSession),
    Multilingual(&'a dyn RuntimeSession, LanguageHint),
}

impl Encoder<'_> {
    pub(super) fn run(
        self,
        values: Vec<f32>,
        grid: &V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<Encoded, GigasttError> {
        let mel = grid.mel_frames();
        if values.len() != N_MELS * mel || values.iter().any(|x| !x.is_finite()) {
            return Err(inference_error(anyhow!("invalid v4 mel tensor")));
        }
        let length =
            i64::try_from(grid.valid_mel_frames()).map_err(|err| inference_error(err.into()))?;
        let mel = f32_tensor(&[1, N_MELS, mel], values)?;
        let length = i64_tensor(&[1], vec![length])?;
        let (outputs, channels) = match self {
            Self::Bilingual(session) => (run_session(session, &[mel, length], cancel)?, CHANNELS),
            Self::Multilingual(session, language) => {
                let vector = f32_tensor(&[1, 32], Vec::from(language.as_vector()))?;
                (
                    run_session(session, &[mel, length, vector], cancel)?,
                    MULTILINGUAL_CHANNELS,
                )
            }
        };
        Encoded::from_profile_outputs(outputs, grid, channels).map_err(inference_error)
    }
}
