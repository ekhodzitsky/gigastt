//! Fail closed on missing measurements, regressions, or unverified releases.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub mod criterion;
pub mod paired;
pub mod provenance;
pub mod release;
pub mod speaker;

/// A JSON measurement must be finite and numeric, never a boolean.
pub fn number(value: &Value, positive: bool) -> Result<f64> {
    let value = value
        .as_f64()
        .with_context(|| format!("invalid measurement: {value:?}"))?;
    ensure!(value.is_finite(), "invalid measurement: {value}");
    ensure!(!positive || value > 0.0, "nonpositive measurement: {value}");
    Ok(value)
}

/// Load measurement data exactly from the expected file.
pub fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

/// True for full lowercase SHA-1 or SHA-256 strings.
pub fn lower_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Source and helper paths are relative to the tool checkout, not cwd.
pub fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Walk real directories, not directory symlinks, to match recursive report globbing.
pub fn walk(path: &Path, visit: &mut impl FnMut(&Path) -> Result<()>) -> Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let child = entry.path();
        visit(&child)?;
        if entry.file_type()?.is_dir() {
            walk(&child, visit)?;
        }
    }
    Ok(())
}
