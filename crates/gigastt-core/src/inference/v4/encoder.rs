//! Acoustic output shared by full-context and streaming v4 decoders.
use super::{V4FrameGrid, session::f32_output};
use crate::runtime::{Tensor, TensorData};
use anyhow::{Context, Result as AnyResult, anyhow, ensure};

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
}
