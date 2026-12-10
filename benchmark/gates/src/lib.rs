//! Model-independent benchmark comparisons and sidecar-contention reporting.

pub mod dual_constraint;
pub mod resampling;
pub mod sidecar;

use anyhow::{Context, Result};
use serde::{Serialize, de::DeserializeOwned};
use std::{fs, io::BufReader, path::Path};

/// Decode a recorded measurement with path context on error.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let reader =
        BufReader::new(fs::File::open(path).with_context(|| format!("open {}", path.display()))?);
    serde_json::from_reader(reader).with_context(|| format!("parse {}", path.display()))
}

/// Keep benchmark artifacts human-readable and terminated by a newline.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let text = format!("{}\n", serde_json::to_string_pretty(value)?);
    fs::write(path, text).with_context(|| format!("write {}", path.display()))
}
