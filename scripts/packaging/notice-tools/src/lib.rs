//! Verify source-locked decoder redistribution notices before staging or checking archives.

mod archive;
mod pins;

pub use archive::check_archive;

use anyhow::{Context, Result, ensure};
use pins::{PACKAGES, Package};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// A verified notice relative to the distribution root, with its unchanged source bytes.
pub struct Notice {
    pub relative: String,
    pub data: Vec<u8>,
}

/// Locate the source checkout containing this tool (including when invoked from a crate).
pub fn repository_root() -> PathBuf {
    // Cargo supplies the invoking manifest directory at runtime. A shared target
    // directory may reuse an executable built from a different source checkout.
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    manifest.join("../../..")
}

/// Verify package identities in Cargo.lock and all corresponding checked-in license files.
/// Syom and Unlace are optional for historical Opura-only source revisions.
pub fn verified_payloads(root: &Path) -> Result<Vec<Notice>> {
    let lock = root.join("Cargo.lock");
    let lock = fs::read_to_string(&lock).with_context(|| format!("read {}", lock.display()))?;
    let mut notices = Vec::new();
    for package in &PACKAGES {
        if package_present(&lock, package)? {
            notices.extend(read_notices(root, package)?);
        }
    }
    Ok(notices)
}

fn package_present(lock: &str, package: &Package) -> Result<bool> {
    // Cargo writes one field per line in the generated lockfile. Preserve the
    // original check's exact matching semantics, including rejecting duplicates.
    let name = format!("name = \"{}\"", package.name);
    let version = format!("version = \"{}\"", package.version);
    let checksum = format!("checksum = \"{}\"", package.checksum);
    let mut matches = lock
        .split("[[package]]")
        .filter(|entry| entry.lines().any(|line| line == name));
    let Some(entry) = matches.next() else {
        ensure!(
            !package.required,
            "{} package pin differs from the verified notices",
            package.title
        );
        return Ok(false);
    };
    ensure!(
        matches.next().is_none()
            && entry.lines().any(|line| line == version)
            && entry.lines().any(|line| line == checksum),
        "{} package pin differs from the verified notices",
        package.title
    );
    Ok(true)
}

fn hex_digest(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn read_notices(root: &Path, package: &Package) -> Result<Vec<Notice>> {
    let mut notices = Vec::new();
    for (name, expected) in package.notices {
        let relative = format!("notices/{}-{}/{name}", package.name, package.version);
        let source = root.join("packaging").join(&relative);
        let data = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
        ensure!(
            hex_digest(&data) == *expected,
            "{} notice checksum mismatch for {name}",
            package.title
        );
        notices.push(Notice { relative, data });
    }
    Ok(notices)
}

/// Stage verified notice bytes under a distribution or binding archive's root.
pub fn stage(root: &Path, destination: &Path) -> Result<()> {
    // All source pins and bytes must pass before any destination is modified.
    for notice in verified_payloads(root)? {
        let target = destination.join(&notice.relative);
        let directory = target
            .parent()
            .context("notice path has no staging directory")?;
        fs::create_dir_all(directory).with_context(|| format!("create {}", directory.display()))?;
        fs::write(&target, notice.data).with_context(|| format!("write {}", target.display()))?;
    }
    Ok(())
}
