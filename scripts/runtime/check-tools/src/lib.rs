//! Model-free engineering checks with shared input and digest helpers.

pub mod android;
pub mod lifecycle;
pub mod model_baseline;
pub mod release;
pub mod runtime_isolation;
pub mod wer;

use anyhow::{Context, Result};
pub use gigastt_tool_support::file_digest;
use serde_json::Value;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

/// Locate the repository (or the trusted sparse checkout containing this tool).
pub fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Parse a JSON file and include its path in any failure.
pub fn read_json(path: &Path) -> Result<Value> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(file).with_context(|| format!("parse {}", path.display()))
}
