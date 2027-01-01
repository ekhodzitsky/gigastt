use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::runtime::{
    error::RuntimeError,
    factory::{Runtime, RuntimeFactory},
    session::RuntimeSession,
    tensor::{Shape, Tensor},
};

/// Factory that builds a [`MockRuntime`] from a map of scripted sessions.
///
/// Each entry is keyed by the stem of the model path the engine will load,
/// e.g. `v3_rnnt_encoder` for `/path/v3_rnnt_encoder.onnx`.
#[derive(Clone, Default)]
pub struct MockFactory {
    sessions: HashMap<String, Arc<MockSession>>,
}

#[allow(dead_code, reason = "Mock helpers used by selected tests")]
impl MockFactory {
    pub fn new(sessions: HashMap<String, Arc<MockSession>>) -> Self {
        Self { sessions }
    }
}

impl RuntimeFactory for MockFactory {
    fn create(&self, _intra_threads: usize) -> Result<Box<dyn Runtime>, RuntimeError> {
        Ok(Box::new(MockRuntime {
            sessions: self.sessions.clone(),
        }))
    }

    fn cpu_fallback(&self) -> Box<dyn RuntimeFactory> {
        Box::new(self.clone())
    }

    fn verify_on_disk_checksums(&self) -> bool {
        false
    }
}

/// Mock runtime that hands out pre-configured [`MockSession`]s by path stem.
#[derive(Clone)]
pub struct MockRuntime {
    sessions: HashMap<String, Arc<MockSession>>,
}

impl Runtime for MockRuntime {
    fn load_session(
        &self,
        model_path: &Path,
        _is_encoder: bool,
    ) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
        let key = model_path
            .file_stem()
            .ok_or_else(|| RuntimeError::LoadFailed {
                path: model_path.into(),
                message: "empty path".into(),
            })?
            .to_string_lossy();
        let session = self
            .sessions
            .get(key.as_ref())
            .ok_or_else(|| RuntimeError::LoadFailed {
                path: model_path.into(),
                message: format!("no mock for {key}"),
            })?;
        Ok(Box::new(session.as_ref().clone()))
    }
}

/// Mock ONNX session that validates input shapes and returns pre-recorded outputs.
///
/// Intended for unit tests that exercise the engine and decode loop without
/// loading real model files.
pub struct MockSession {
    pub expected_inputs: Vec<Shape>,
    pub outputs: Vec<Tensor>,
    /// Optional per-call output script overriding `outputs` (see
    /// [`MockSession::with_script`]).
    script: Option<Vec<Vec<Tensor>>>,
    call_count: AtomicUsize,
    /// When false, `run` skips input-count and shape checks so a scripted
    /// encoder can accept any audio length (REST/SSE/jobs tests).
    check_inputs: bool,
}

#[allow(dead_code, reason = "Mock helpers used by selected tests")]
impl MockSession {
    pub fn new(expected_inputs: Vec<Shape>, outputs: Vec<Tensor>) -> Self {
        Self {
            expected_inputs,
            outputs,
            script: None,
            call_count: AtomicUsize::new(0),
            check_inputs: true,
        }
    }

    /// Return `outputs` for every call and accept any input tensors.
    ///
    /// Used for encoder mocks whose time dimension follows the clip length.
    pub fn unconstrained(outputs: Vec<Tensor>) -> Self {
        Self {
            check_inputs: false,
            ..Self::new(Vec::new(), outputs)
        }
    }

    /// Return scripted outputs per call instead of the fixed `outputs`: call
    /// `i` (0-based) returns `script[min(i, script.len() - 1)]`, so the last
    /// entry repeats once the script is exhausted. An empty script is ignored.
    pub fn with_script(mut self, script: Vec<Vec<Tensor>>) -> Self {
        self.script = Some(script);
        self
    }

    /// Number of times [`RuntimeSession::run`] has been called on this session.
    pub fn call_count(&self) -> usize {
        self.call_count.load(Ordering::Relaxed)
    }
}

impl Clone for MockSession {
    fn clone(&self) -> Self {
        Self {
            expected_inputs: self.expected_inputs.clone(),
            outputs: self.outputs.clone(),
            script: self.script.clone(),
            call_count: AtomicUsize::new(self.call_count.load(Ordering::Relaxed)),
            check_inputs: self.check_inputs,
        }
    }
}

impl RuntimeSession for MockSession {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        if self.check_inputs {
            if inputs.len() != self.expected_inputs.len() {
                return Err(RuntimeError::InvalidInputCount {
                    expected: self.expected_inputs.len(),
                    got: inputs.len(),
                });
            }
            for (actual, expected) in inputs.iter().zip(self.expected_inputs.iter()) {
                if actual.shape() != expected {
                    return Err(RuntimeError::InvalidShape {
                        expected: expected.clone(),
                        got: actual.shape().clone(),
                    });
                }
            }
        }
        let call = self.call_count.fetch_add(1, Ordering::Relaxed);
        if let Some(script) = &self.script
            && !script.is_empty()
        {
            return Ok(script[call.min(script.len() - 1)].clone());
        }
        Ok(self.outputs.clone())
    }
}

#[cfg(test)]
mod tests;
