//! Shared streaming verification and repository paths for model maintenance.
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    process::Command,
};

pub mod bundle;
pub mod external_index;
pub mod fp32;
pub mod frontend;
pub mod recognition;

pub fn repository_root() -> Result<PathBuf> {
    let result = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    ensure!(result.status.success(), "run inside the repository");
    Ok(PathBuf::from(String::from_utf8(result.stdout)?.trim()))
}

pub fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hex(&hash.finalize()))
}

pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(DIGITS[usize::from(byte >> 4)] as char);
        text.push(DIGITS[usize::from(byte & 15)] as char);
    }
    text
}

pub fn verify(path: &Path, checksum: &str) -> Result<()> {
    ensure!(
        checksum.len() == 64
            && checksum
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "invalid SHA-256 pin"
    );
    ensure!(
        digest(path)? == checksum,
        "SHA-256 mismatch: {}",
        path.display()
    );
    Ok(())
}

pub fn present(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub fn absolute(path: &Path) -> Result<PathBuf> {
    let path = if path.starts_with("~") {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        PathBuf::from(home).join(path.strip_prefix("~")?)
    } else {
        path.to_path_buf()
    };
    Ok(std::path::absolute(path)?)
}

pub fn download(url: &str, output: &Path, limit: u64) -> Result<()> {
    let status = Command::new("curl")
        .args([
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https,file",
            "--proto-redir",
            "=https",
            "--max-time",
            "120",
            "--max-filesize",
        ])
        .arg(limit.to_string())
        .arg("--output")
        .arg(output)
        .arg(url)
        .status()?;
    ensure!(status.success(), "download failed: {status}");
    Ok(())
}

pub fn copy_bounded(source: impl Read, output: &Path, size: u64) -> Result<()> {
    let mut target = File::create_new(output)?;
    let actual = io::copy(&mut source.take(size + 1), &mut target)?;
    if actual != size {
        bail!("Unexpected size: {}", output.display());
    }
    Ok(())
}
