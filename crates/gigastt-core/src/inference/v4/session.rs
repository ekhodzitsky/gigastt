//! Cancellable execution, tensor checks and score selection shared by the v4 graph sessions.
use crate::error::GigasttError;
use crate::runtime::{RuntimeSession, Shape, Tensor, TensorData};
use anyhow::{Result as AnyResult, ensure};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), GigasttError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(GigasttError::Cancelled)
    } else {
        Ok(())
    }
}

pub(super) fn run_session(
    session: &dyn RuntimeSession,
    inputs: &[Tensor],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Tensor>, GigasttError> {
    check_cancel(cancel)?;
    let result = session.run(inputs);
    check_cancel(cancel)?;
    result.map_err(Into::into)
}

pub(super) fn f32_tensor(shape: &[usize], data: Vec<f32>) -> Result<Tensor, GigasttError> {
    let shape = Shape::new(shape.to_vec());
    Ok(Tensor::new(shape, TensorData::F32(data))?)
}
pub(super) fn i64_tensor(shape: &[usize], data: Vec<i64>) -> Result<Tensor, GigasttError> {
    let shape = Shape::new(shape.to_vec());
    Ok(Tensor::new(shape, TensorData::I64(data))?)
}
pub(super) fn f32_output(tensor: Tensor, shape: &[usize], label: &str) -> AnyResult<Vec<f32>> {
    ensure!(tensor.shape().dims() == shape, "unexpected {label} shape");
    let TensorData::F32(data) = tensor.into_data() else {
        anyhow::bail!("unexpected {label} element type");
    };
    ensure!(data.iter().all(|v| v.is_finite()), "non-finite {label}");
    Ok(data)
}

pub(super) fn argmax_first(row: &[f32]) -> usize {
    // Only validated, finite, nonempty log-softmax rows reach here. Strict
    // comparison retains the first index on an equal score (author argmax).
    let mut best = 0;
    for (index, &value) in row.iter().enumerate().skip(1) {
        if value > row[best] {
            best = index;
        }
    }
    best
}
