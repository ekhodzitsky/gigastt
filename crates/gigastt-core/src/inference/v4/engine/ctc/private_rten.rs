// Diagnostic-only same-consumer runtime comparison.
use crate::{
    model::VerifiedV4CtcGraph,
    runtime::{
        RuntimeError, RuntimeSession, Shape, Tensor, TensorData, ort::v4::load_verified_ctc_cpu,
    },
};
use rten::{DataType, Dimension, Model, RunOptions, ThreadPool, ValueType, ValueView};
use rten_tensor::Layout;
use std::{env, path::PathBuf, sync::Arc};

fn run_error(error: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::InferenceFailed(error.to_string())
}
fn load_error(error: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::LoadFailed {
        path: PathBuf::new(),
        message: error.to_string(),
    }
}

pub(super) fn load_encoder(
    graph: VerifiedV4CtcGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    match env::var("GIGASTT_PRIVATE_CTC_EXECUTOR").as_deref() {
        Ok("ort") | Err(env::VarError::NotPresent) => load_verified_ctc_cpu(graph),
        Ok("rten") => Ok(Box::new(RtenEncoder::load(graph)?)),
        _ => Err(load_error("invalid private CTC executor")),
    }
}

struct RtenEncoder {
    model: Model,
    pool: Arc<ThreadPool>,
}

impl RtenEncoder {
    fn load(graph: VerifiedV4CtcGraph) -> Result<Self, RuntimeError> {
        let model = Model::load(graph.into_bytes()).map_err(load_error)?;
        let inputs = ["audio_signal", "length"].map(|name| model.node_id(name));
        let outputs = ["encoded", "encoded_len"].map(|name| model.node_id(name));
        let inputs = [
            inputs[0].as_ref().map_err(load_error)?,
            inputs[1].as_ref().map_err(load_error)?,
        ];
        let outputs = [
            outputs[0].as_ref().map_err(load_error)?,
            outputs[1].as_ref().map_err(load_error)?,
        ];
        if !model.input_ids().iter().eq(inputs) || !model.output_ids().iter().eq(outputs) {
            return Err(load_error("unexpected RTen encoder outlet names/order"));
        }
        for (id, dtype, axes) in [
            (*inputs[0], DataType::Float, &[None, Some(64), None][..]),
            (*inputs[1], DataType::Int32, &[None][..]),
            (*outputs[0], DataType::Float, &[None, Some(768), None][..]),
            (*outputs[1], DataType::Int32, &[None][..]),
        ] {
            let info = model
                .node_info(id)
                .ok_or_else(|| load_error("missing RTen encoder outlet metadata"))?;
            if info.dtype() != Some(ValueType::Tensor(dtype)) {
                return Err(load_error("unexpected RTen encoder outlet dtype"));
            }
            let shape = info
                .shape()
                .ok_or_else(|| load_error("missing RTen encoder outlet shape"))?;
            if shape.len() != axes.len()
                || !shape
                    .iter()
                    .zip(axes)
                    .all(|(axis, expected)| match (axis, expected) {
                        (Dimension::Fixed(actual), Some(expected)) => actual == expected,
                        (Dimension::Symbolic(_), None) => true,
                        // The verified export's encoder channel is symbolic.
                        (Dimension::Symbolic(_), Some(768)) => id == *outputs[0],
                        _ => false,
                    })
            {
                return Err(load_error("unexpected RTen encoder outlet shape"));
            }
        }
        Ok(Self {
            model,
            pool: Arc::new(ThreadPool::with_num_threads(1)),
        })
    }
}

impl RuntimeSession for RtenEncoder {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        let [mel, length] = inputs else {
            return Err(RuntimeError::InvalidInputCount {
                expected: 2,
                got: inputs.len(),
            });
        };
        let shape = mel.shape().dims();
        if !matches!(shape,[1,64,t] if *t>0) || length.shape().dims() != [1] {
            return Err(run_error("unexpected RTen encoder input geometry"));
        }
        let mv = mel.view();
        let lv = length.view();
        let values = mv
            .data()
            .as_f32()
            .ok_or_else(|| RuntimeError::UnsupportedElementType(mel.element_type()))?;
        let ls = lv
            .data()
            .as_i64()
            .ok_or_else(|| RuntimeError::UnsupportedElementType(length.element_type()))?;
        let [valid] = ls else {
            return Err(run_error("unexpected RTen length count"));
        };
        let len = [i32::try_from(*valid).map_err(run_error)?];
        if len[0] <= 0 || usize::try_from(len[0]).map_err(run_error)? > shape[2] {
            return Err(run_error("invalid RTen encoder valid input length"));
        }
        let features = ValueView::from_shape([1, 64, shape[2]], values).map_err(run_error)?;
        let lengths = ValueView::from_shape([1], &len).map_err(run_error)?;
        let [encoded, out_len] = self
            .model
            .run_n(
                vec![
                    (self.model.input_ids()[0], features.into()),
                    (self.model.input_ids()[1], lengths.into()),
                ],
                self.model.output_ids().try_into().map_err(run_error)?,
                Some(RunOptions::default().with_thread_pool(Some(self.pool.clone()))),
            )
            .map_err(run_error)?;
        let encoded = encoded
            .as_tensor_view::<f32>()
            .ok_or_else(|| run_error("unexpected RTen encoder output type"))?;
        let out_len = out_len
            .as_tensor_view::<i32>()
            .ok_or_else(|| run_error("unexpected RTen encoder length type"))?;
        Ok(vec![
            Tensor::new(
                Shape::new(encoded.shape().to_vec()),
                TensorData::F32(encoded.iter().copied().collect()),
            )?,
            Tensor::new(
                Shape::new(out_len.shape().to_vec()),
                TensorData::I64(out_len.iter().map(|x| i64::from(*x)).collect()),
            )?,
        ])
    }
}
