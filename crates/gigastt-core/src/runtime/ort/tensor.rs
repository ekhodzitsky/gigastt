use ort::session::SessionInputValue;
use ort::value::{
    PrimitiveTensorElementType, Tensor as OrtTensor, TensorElementType, TensorRef, Value,
};

use crate::runtime::{
    error::RuntimeError,
    tensor::{Shape, Tensor, TensorData, TensorDataView},
};

impl Tensor {
    fn ort_shape(&self) -> Vec<i64> {
        self.shape().dims().iter().map(|&d| d as i64).collect()
    }

    /// Converts this owned tensor into an `ort` value.
    pub fn into_ort_value(self) -> Result<Value, RuntimeError> {
        let shape = self.ort_shape();
        match self.into_data() {
            TensorData::F32(data) => OrtTensor::from_array((shape, data)).map(|t| t.into_dyn()),
            TensorData::I32(data) => OrtTensor::from_array((shape, data)).map(|t| t.into_dyn()),
            TensorData::I64(data) => OrtTensor::from_array((shape, data)).map(|t| t.into_dyn()),
        }
        .map_err(RuntimeError::inference)
    }

    /// Returns a borrowed `ort` input value backed by this tensor's data.
    ///
    /// The returned `SessionInputValue` borrows from `self`; the caller must
    /// keep this tensor alive for the duration of the `run` call.
    pub fn as_ort_input(&self) -> Result<SessionInputValue<'_>, RuntimeError> {
        let shape = self.ort_shape();
        match self.view().data() {
            TensorDataView::F32(data) => {
                TensorRef::from_array_view((shape, *data)).map(SessionInputValue::from)
            }
            TensorDataView::I32(data) => {
                TensorRef::from_array_view((shape, *data)).map(SessionInputValue::from)
            }
            TensorDataView::I64(data) => {
                TensorRef::from_array_view((shape, *data)).map(SessionInputValue::from)
            }
        }
        .map_err(RuntimeError::inference)
    }
}

/// Converts an `ort` tensor value into our owned tensor type.
pub fn value_to_tensor(value: Value) -> Result<Tensor, RuntimeError> {
    match *value.data_type() {
        TensorElementType::Float32 => copy_tensor(&value, TensorData::F32),
        TensorElementType::Int32 => copy_tensor(&value, TensorData::I32),
        TensorElementType::Int64 => copy_tensor(&value, TensorData::I64),
        other => Err(RuntimeError::InferenceFailed(format!(
            "unsupported element type: {other:?}"
        ))),
    }
}

fn copy_tensor<T: PrimitiveTensorElementType + Copy>(
    value: &Value,
    storage: fn(Vec<T>) -> TensorData,
) -> Result<Tensor, RuntimeError> {
    let (shape, data) = value
        .try_extract_tensor::<T>()
        .map_err(RuntimeError::inference)?;
    let dims = shape.iter().map(|&d| d as usize).collect();
    Tensor::new(Shape::new(dims), storage(data.to_vec()))
}

#[cfg(test)]
mod tests;
