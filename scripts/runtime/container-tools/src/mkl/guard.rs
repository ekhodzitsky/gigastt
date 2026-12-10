//! Exact byte-size/hash verification, exclusive files and no-replace publication.
use super::profile::Pin;
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, Write},
    path::Path,
};

const CHUNK: usize = 1024 * 1024;

fn regular_reader(path: &Path) -> Result<File> {
    #[cfg(unix)]
    let file = {
        use rustix::fs::{Mode, OFlags};
        File::from(rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )?)
    };
    #[cfg(not(unix))]
    let file = File::open(path)?;
    ensure!(file.metadata()?.is_file(), "Unqualified artifact type");
    Ok(file)
}

/// Copy exactly the trusted size and verify the hash; refuse truncation or extra bytes.
pub fn transfer(source: &mut impl Read, target: &mut impl Write, pin: &Pin) -> Result<()> {
    ensure!(pin.valid(), "Invalid artifact pin");
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK];
    let mut remaining = pin.bytes;
    while remaining > 0 {
        let count = remaining.min(CHUNK as u64) as usize;
        let count = source.read(&mut buffer[..count])?;
        ensure!(count > 0, "Truncated artifact: {}", pin.file);
        target.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    ensure!(
        source.read(&mut [0])? == 0,
        "Unexpected artifact size: {}",
        pin.file
    );
    ensure!(
        crate::hex(hash.finalize().as_slice()) == pin.sha256,
        "Unqualified artifact SHA-256: {}",
        pin.file
    );
    Ok(())
}

pub fn verify_file(path: &Path, pin: &Pin) -> Result<()> {
    let mut file = regular_reader(path)?;
    ensure!(
        file.metadata()?.len() == pin.bytes,
        "Unqualified artifact size: {}",
        pin.file
    );
    transfer(&mut file, &mut io::sink(), pin)
}

pub fn copy_pinned(source: &Path, target: &Path, pin: &Pin) -> Result<File> {
    let mut source = regular_reader(source)?;
    ensure!(
        source.metadata()?.len() == pin.bytes,
        "Unqualified wheel size"
    );
    let mut copy = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(target)?;
    transfer(&mut source, &mut copy, pin)?;
    copy.sync_all()?;
    copy.rewind()?;
    Ok(copy)
}

pub fn ensure_absent(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => anyhow::bail!("Output runtime directory must not exist"),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub fn publish(staging: &Path, destination: &Path) -> Result<()> {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, staging, CWD, destination, RenameFlags::NOREPLACE)?;
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    anyhow::bail!("Atomic no-replace directory publication is unavailable")
}

#[cfg(test)]
mod tests;
