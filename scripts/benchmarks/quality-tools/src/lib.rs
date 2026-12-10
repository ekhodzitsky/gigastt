//! Frozen model quality, corpus preparation and measurement contracts.
use anyhow::{Context, Result, ensure};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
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

pub fn digest_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub fn digest(path: &Path) -> Result<String> {
    let mut reader = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hex(&hasher.finalize()))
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

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(DIGITS[usize::from(byte >> 4)] as char);
        text.push(DIGITS[usize::from(byte & 15)] as char);
    }
    text
}

pub mod longform;

pub mod stitch;

pub mod resources;
