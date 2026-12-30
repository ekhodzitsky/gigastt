use super::{error::RuntimeError, tensor::Tensor};

/// One loaded model session: encoder, decoder, or joiner.
pub trait RuntimeSession: Send + Sync + 'static {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError>;

    /// Run into caller-owned, flattened f32 output buffers in model output order.
    ///
    /// The number of destinations must match the model outputs. Output count and
    /// types are validated before changing any destination. Buffers retain their
    /// capacity across calls and remain owned by the caller after this returns.
    /// Shapes are intentionally omitted; use `run` when output dimensions matter.
    /// The default preserves existing backends by copying their owned outputs;
    /// optimized backends may copy directly from runtime-owned output storage.
    fn run_f32_into(
        &self,
        inputs: &[Tensor],
        destinations: &mut [&mut Vec<f32>],
    ) -> Result<(), RuntimeError> {
        let outputs = self.run(inputs)?;
        check_output_count(outputs.len(), destinations.len())?;
        for output in &outputs {
            if output.view().data().as_f32().is_none() {
                return Err(RuntimeError::UnsupportedElementType(output.element_type()));
            }
        }
        for (output, destination) in outputs.iter().zip(destinations) {
            if let Some(data) = output.view().data().as_f32() {
                destination.clear();
                destination.extend_from_slice(data);
            }
        }
        Ok(())
    }

    /// Low-latency encoder path used by streaming windows.
    ///
    /// Default delegates to [`Self::run`]. The ANE encoder overrides this to
    /// accept a lower pad fill floor so short streaming windows can pad into the
    /// smallest eligible bucket instead of falling back to ort.
    fn run_low_latency(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        self.run(inputs)
    }

    /// True when this encoder runs on the ANE fixed-shape pad-up path.
    ///
    /// Used to pick a longer long-form chunk window (30s fills ANE bucket 3000
    /// nearly full; ort keeps 24s for peak activation memory). Default false.
    fn is_ane_encoder(&self) -> bool {
        false
    }
}

pub(in crate::runtime) fn check_output_count(
    outputs: usize,
    destinations: usize,
) -> Result<(), RuntimeError> {
    if outputs != destinations {
        return Err(RuntimeError::InferenceFailed(format!(
            "expected {outputs} output buffers, got {destinations}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
