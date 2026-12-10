//! Prepare the exact pinned MKL runtime from a local wheel, without network or system installation.
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

mod compiler;
mod guard;
mod profile;
mod wheel;

use profile::Profile;

/// Build a private verified closure and publish only the complete runtime directory.
pub fn build(wheel_path: &Path, runtime: &Path, cc: &Path, source_dir: &Path) -> Result<()> {
    let source_dir = source_dir.canonicalize()?;
    let profile = Profile::load(&source_dir)?;
    let wheel_path = wheel_path.canonicalize()?;
    let runtime = std::path::absolute(runtime)?;
    guard::ensure_absent(&runtime)?;
    let parent = runtime.parent().context("Runtime parent is missing")?;
    ensure!(parent.is_dir(), "Runtime parent must exist");
    let workspace = tempfile::Builder::new()
        .prefix("v4-mkl-")
        .tempdir_in(parent)?;
    // Use a private verified snapshot; extraction and RECORD checks consume these exact bytes.
    let private_wheel = guard::copy_pinned(
        &wheel_path,
        &workspace.path().join("wheel.zip"),
        &profile.wheel,
    )?;
    let directory = workspace.path().join("runtime");
    fs::create_dir(&directory)?;
    wheel::extract(private_wheel, &directory, &profile)?;
    compiler::compile(cc, &source_dir, &directory, &profile)?;
    guard::verify_file(&directory.join(&profile.shim.file), &profile.shim)?;
    guard::publish(&directory, &runtime)?;
    println!("Qualified runtime created: {}", runtime.display());
    Ok(())
}
