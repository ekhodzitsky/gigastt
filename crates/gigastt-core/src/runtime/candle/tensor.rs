//! Bridge between the runtime-abstraction [`Tensor`] type and `candle_core::Tensor`.
//!
//! ISOLATION: `candle_core` is referenced only here and in the sibling candle
//! modules; the rest of the crate never sees a `candle_core::Tensor`.

use candle_core::{DType, Device, Tensor as CandleTensor};

use crate::runtime::{
    error::RuntimeError,
    tensor::{Shape, Tensor, TensorData, TensorDataView},
};

/// Convert a runtime [`Tensor`] into a `candle_core::Tensor` on `dev`.
///
/// Supports F32, I64, and I32 element types. The candle tensor preserves the
/// source shape; this adapter widens I32 to I64 for length inputs.
pub(crate) fn to_candle(t: &Tensor, dev: &Device) -> Result<CandleTensor, RuntimeError> {
    let dims = t.shape().dims();
    match t.view().data() {
        TensorDataView::F32(data) => CandleTensor::from_slice(data, dims, dev),
        TensorDataView::I64(data) => CandleTensor::from_slice(data, dims, dev),
        TensorDataView::I32(data) => {
            let widened: Vec<i64> = data.iter().copied().map(i64::from).collect();
            CandleTensor::from_slice(&widened, dims, dev)
        }
    }
    .map_err(RuntimeError::inference)
}

/// Convert a `candle_core::Tensor` back into a runtime [`Tensor`].
///
/// Branches on the candle dtype to preserve element type (mirrors `to_candle`'s
/// dtype switch): F32 -> [`TensorData::F32`], I64 -> [`TensorData::I64`]. I32 is
/// widened by `to_candle` and comes back as I64. Other output dtypes are rejected.
pub(crate) fn from_candle(c: &CandleTensor) -> Result<Tensor, RuntimeError> {
    let dims = c.dims().to_vec();
    let flat = c.flatten_all().map_err(RuntimeError::inference)?;
    let data = match c.dtype() {
        DType::F32 => TensorData::F32(flat.to_vec1::<f32>().map_err(RuntimeError::inference)?),
        DType::I64 => TensorData::I64(flat.to_vec1::<i64>().map_err(RuntimeError::inference)?),
        other => {
            return Err(RuntimeError::InferenceFailed(format!(
                "from_candle: unsupported candle dtype {other:?}"
            )));
        }
    };
    Tensor::new(Shape::new(dims), data)
}

#[cfg(test)]
mod tests;
