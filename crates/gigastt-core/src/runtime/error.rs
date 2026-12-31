use std::path::PathBuf;

use thiserror::Error;

use super::tensor::{ElementType, Shape};

/// Errors produced by the runtime abstraction layer.
#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("failed to load model: {message}")]
    LoadFailed { path: PathBuf, message: String },

    #[error("inference failed: {0}")]
    InferenceFailed(String),

    #[error("invalid tensor shape: expected {expected:?}, got {got:?}")]
    InvalidShape { expected: Shape, got: Shape },

    #[error("unsupported element type: {0:?}")]
    UnsupportedElementType(ElementType),

    #[error("invalid input count: expected {expected}, got {got}")]
    InvalidInputCount { expected: usize, got: usize },

    #[error("tensor data length mismatch: expected {expected}, got {got}")]
    DataLengthMismatch { expected: usize, got: usize },
}

impl RuntimeError {
    pub(in crate::runtime) fn inference(error: impl std::fmt::Display) -> Self {
        Self::InferenceFailed(error.to_string())
    }
}

#[cfg(test)]
mod tests;
