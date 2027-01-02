//! Static WeSpeaker via one serialized Core ML model and lazy ORT fallbacks.
//! Both exports are already compiled and can live in a read-only model directory.
use super::bridge::{SharedModel, load_precompiled, predict_f32};
use crate::model::{SPEAKER_MODEL_SHA256, verify_pinned_checksum};
use crate::runtime::{Runtime, RuntimeError, RuntimeSession, Shape, Tensor, TensorData};
use objc2::rc::autoreleasepool;
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

const NET: &str = "b3f4b361b61f456145501f93b8b208ba58e9333188d49a0fad6d364dd29497e1";
const SHAPE: &str = "6a4665c742e99e2a1c34d4e5fcacc0a7f29037c6c3806e9cb49b73c31b1960ac";
const WEIGHTS: &str = "a1a55a981933de666563da2fe9792b23b538a88ff10b6541620f349fd0a6e9f9";

const PROGRAM: &str = "a6fe3e5ef6d4c2b203d7bb5839c3dba29f1cc4d19ca0747ac521940ae28f3721";
const ANE_WEIGHTS: &str = "f602136ff6f9b7f429b9ed2ea919a8eae813932450a585a48719034a46578bc6";

pub(crate) fn ane_package(path: &Path) -> Option<PathBuf> {
    let dir = path.with_extension("ane.mlmodelc");
    dir.is_dir().then_some(dir)
}

fn open_ane(path: &Path, dir: &Path) -> anyhow::Result<SharedModel> {
    verify_pinned_checksum(path, SPEAKER_MODEL_SHA256)?;
    verify_pinned_checksum(&dir.join("model.mil"), PROGRAM)?;
    verify_pinned_checksum(&dir.join("weights/weight.bin"), ANE_WEIGHTS)?;
    let model = autoreleasepool(|_| load_precompiled(dir, true))?;
    tracing::info!("using Core ML CPUAndNeuralEngine for WeSpeaker");
    Ok(model)
}

fn open(path: &Path) -> Option<SharedModel> {
    if let Some(dir) = ane_package(path) {
        match open_ane(path, &dir) {
            Ok(model) => return Some(model),
            Err(e) => tracing::warn!(%e, "WeSpeaker ANE export unavailable, trying CPU"),
        }
    }
    let dir = path.with_extension("mlmodelc");
    if !dir.is_dir() {
        return None;
    }
    verified(path, &dir)
        .inspect(|_| tracing::info!("using static Core ML speaker model on CPU"))
        .inspect_err(|e| tracing::warn!(%e, "using ORT instead of Core ML for WeSpeaker"))
        .ok()
}

fn verified(path: &Path, dir: &Path) -> anyhow::Result<SharedModel> {
    verify_pinned_checksum(path, SPEAKER_MODEL_SHA256)?;
    verify_pinned_checksum(&dir.join("model.espresso.net"), NET)?;
    verify_pinned_checksum(&dir.join("model.espresso.shape"), SHAPE)?;
    verify_pinned_checksum(&dir.join("model.espresso.weights"), WEIGHTS)?;
    Ok(autoreleasepool(|_| load_precompiled(dir, false))?)
}

struct Speaker {
    model: Mutex<Option<SharedModel>>,
    cpu: Arc<dyn Runtime>,
    path: PathBuf,
}

struct Slot {
    shared: Arc<Speaker>,
    fallback: OnceLock<Result<Box<dyn RuntimeSession>, RuntimeError>>,
}

pub(crate) fn sessions(
    path: &Path,
    count: usize,
    cpu: Arc<dyn Runtime>,
) -> Option<Vec<Box<dyn RuntimeSession>>> {
    let model = open(path)?;
    let shared = Arc::new(Speaker {
        model: Mutex::new(Some(model)),
        cpu,
        path: path.into(),
    });
    Some((0..count).map(|_| Slot::boxed(shared.clone())).collect())
}

impl Slot {
    fn boxed(shared: Arc<Speaker>) -> Box<dyn RuntimeSession> {
        Box::new(Self {
            shared,
            fallback: OnceLock::new(),
        })
    }
}

impl Speaker {
    fn predict(&self, input: &Tensor) -> Option<Tensor> {
        if input.shape().dims() != [1, 148, 80] {
            return None;
        }
        let mut slot = self.model.lock();
        let model = slot.as_ref()?;
        let data = input.view().data().as_f32()?;
        // The second plane recovers precision lost by the Float16 bridge.
        let residual = data
            .iter()
            .map(|&x| (x - half::f16::from_f32(x).to_f32()) * 1024.);
        let packed: Vec<_> = data.iter().copied().chain(residual).collect();
        let result = autoreleasepool(|_| predict_f32(model, &packed, &[1, 296, 80]));
        if let Ok((v, _)) = result
            && v.len() == 256
            && v.iter().all(|x| x.is_finite())
        {
            return Tensor::new(Shape::new(vec![1, 256]), TensorData::F32(v)).ok();
        }
        *slot = None;
        tracing::warn!("Core ML speaker prediction failed, switching to ONNX Runtime");
        None
    }
}

impl RuntimeSession for Slot {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        if let [input] = inputs
            && let Some(output) = self.shared.predict(input)
        {
            return Ok(vec![output]);
        }
        self.fallback
            .get_or_init(|| {
                let path = &self.shared.path;
                verify_pinned_checksum(path, SPEAKER_MODEL_SHA256)
                    .map_err(RuntimeError::inference)?;
                self.shared.cpu.load_session(path, true)
            })
            .as_ref()
            .map_err(RuntimeError::inference)?
            .run(inputs)
    }
}

#[cfg(test)]
mod tests;
