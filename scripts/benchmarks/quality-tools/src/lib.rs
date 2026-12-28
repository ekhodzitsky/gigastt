//! Frozen model quality, corpus preparation and measurement contracts.
use anyhow::{Context, Result, ensure};
pub use gigastt_tool_support::{digest as digest_bytes, file_digest as digest};
use serde::de::DeserializeOwned;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

pub mod alignment;
pub mod measure;
pub mod normalize;
pub mod prepare;
pub mod quality;
pub mod short;
pub mod wav;

pub const LONG_MANIFEST: &str = "benchmark/manifests/russian/longform_stitch.json";
pub const SHORT_MANIFEST: &str = "benchmark/manifests/russian/golos_crowd_1k.json";
pub const RELEASE: &str = "benchmark/model-release.json";

pub fn repository_root() -> Result<PathBuf> {
    let result = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    ensure!(result.status.success(), "run inside the repository");
    Ok(PathBuf::from(String::from_utf8(result.stdout)?.trim()))
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(File::open(path).with_context(|| format!("open {}", path.display()))?)
        .with_context(|| format!("parse {}", path.display()))
}

pub fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}

pub fn checked_audio(path: &Path, expected: &str) -> Result<()> {
    ensure!(
        digest(path)? == expected,
        "audio checksum mismatch: {}",
        path.display()
    );
    Ok(())
}

pub fn create_output(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    if let Some(parent) = absolute.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&absolute)?;
    Ok(absolute)
}

pub fn home_models() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".gigastt/models")
}

pub mod longform;

pub mod stitch;

pub mod resources;

/// A true gate result indicates that a quality check failed.
pub fn gate_exit(result: Result<bool>) -> std::process::ExitCode {
    use std::process::ExitCode;
    match result {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_measurement<T: clap::Parser>(run: fn(&Path, T) -> Result<()>) -> std::process::ExitCode {
    let options = T::parse();
    let result = repository_root().and_then(|root| run(&root, options));
    gate_exit(result.map(|()| false))
}
