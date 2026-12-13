//! Reproduce the standalone resampling audit without modifying product Cargo files.
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const MANIFEST: &str = r#"[package]
name = "resampling-length-probe"
version = "0.0.0"
edition = "2024"
[features]
file-decode = []
[dependencies]
rubato = "=5.0.0"
anyhow = "=1.0.104"
serde_json = "=1.0.151"
"#;

pub fn default_cache() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join(".cache/gigastt-small-diagnosis/resampling-probe-repro"))
}

pub fn repository() -> Result<PathBuf> {
    let result = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    ensure!(result.status.success(), "run inside repository");
    Ok(PathBuf::from(String::from_utf8(result.stdout)?.trim()))
}

pub fn prepare(root: &Path, cache: &Path) -> Result<PathBuf> {
    let work = std::path::absolute(cache)?;
    let src = work.join("src");
    fs::create_dir_all(&src)?;
    fs::copy(
        root.join("benchmark/gates/probes/resampling_length_probe.rs"),
        src.join("main.rs"),
    )?;
    fs::copy(
        root.join("crates/gigastt-core/src/inference/audio/resample.rs"),
        src.join("production.rs"),
    )?;
    let manifest = work.join("Cargo.toml");
    fs::write(&manifest, MANIFEST)?;
    Ok(manifest)
}

pub fn run(root: &Path, cache: &Path) -> Result<()> {
    let manifest = prepare(root, cache)?;
    let status = Command::new("cargo")
        .args(["run", "--quiet", "--offline", "--manifest-path"])
        .arg(manifest)
        .status()?;
    ensure!(status.success(), "resampling probe failed: {status}");
    Ok(())
}

#[cfg(test)]
mod tests;
