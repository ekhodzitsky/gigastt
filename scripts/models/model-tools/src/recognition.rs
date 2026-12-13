//! Verify and provision pinned model files without replacing a valid cache.
use crate::{absolute, digest, present};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub type Pins = BTreeMap<String, String>;

pub fn pins(path: &Path) -> Result<Pins> {
    let data: Value = serde_json::from_reader(fs::File::open(path)?)?;
    let pins: Pins = serde_json::from_value(data["models"]["rnnt"].clone())?;
    ensure!(pins.len() == 4, "expected exactly four pinned RNNT models");
    for (name, hash) in &pins {
        let safe_name =
            !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\']);
        ensure!(
            safe_name
                && hash.len() == 64
                && hash
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "invalid built-in RNNT model pin"
        );
    }
    Ok(pins)
}

pub fn cache_key(pins: &Pins) -> Result<String> {
    Ok(format!(
        "cache_key=gigastt-rnnt-smoke-{}",
        crate::hex(&Sha256::digest(serde_json::to_vec(pins)?))
    ))
}

pub fn verify_files(directory: &Path, pins: &Pins) -> Result<()> {
    for (name, hash) in pins {
        let path = directory.join(name);
        ensure!(path.is_file(), "missing model file: rnnt/{name}");
        ensure!(digest(&path)? == *hash, "unpinned model: rnnt/{name}");
    }
    Ok(())
}

fn check_cache(directory: &Path, pins: &Pins) -> Result<()> {
    ensure!(
        !present(&directory.join("manifest.toml"))?,
        "manifest present: rnnt/manifest.toml"
    );
    verify_files(directory, pins)
}

pub fn provision(root: &Path, directory: &Path, pins: &Pins) -> Result<()> {
    let directory = absolute(directory)?;
    provision_with(&directory, pins, |path| {
        let status = Command::new("cargo")
            .current_dir(root)
            .args([
                "run",
                "-p",
                "gigastt",
                "--",
                "download",
                "--model-variant",
                "rnnt",
                "--model-dir",
            ])
            .arg(path)
            .arg("--skip-diarization")
            .status()
            .context("run model downloader")?;
        ensure!(status.success(), "downloader {status}");
        Ok(())
    })
}

fn provision_with(
    directory: &Path,
    pins: &Pins,
    download: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    match check_cache(directory, pins) {
        Ok(()) => println!("Verified the pinned RNNT cache; downloader skipped."),
        Err(error) => {
            println!("Recognition model cache needs provisioning: {error}");
            download(directory)?;
            verify_files(directory, pins)?;
        }
    }
    for (name, checksum) in pins {
        println!("{checksum}  {}", directory.join(name).display());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
