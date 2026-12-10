//! Prepare pinned baseline/candidate model directories and the release bundle.
use crate::{absolute, download, present, verify};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
pub struct Manifest {
    tag: String,
    baseline_release: String,
    source_repo: String,
    heads: BTreeMap<String, Recipe>,
}

#[derive(Deserialize)]
struct Recipe {
    source_files: BTreeMap<String, String>,
    baseline_encoder_sha256: String,
    candidate_encoder_sha256: String,
}

pub fn fetch(url: &str, destination: &Path, checksum: &str) -> Result<()> {
    if present(destination)? {
        return verify(destination, checksum);
    }
    let parent = destination.parent().context("destination has no parent")?;
    fs::create_dir_all(parent)?;
    let partial = tempfile::NamedTempFile::new_in(parent)?;
    download(url, partial.path(), 4 * 1024 * 1024 * 1024)?;
    verify(partial.path(), checksum)?;
    partial.persist_noclobber(destination)?;
    Ok(())
}

fn copy_verified(source: &Path, target: &Path, checksum: &str) -> Result<()> {
    if !present(target)? {
        fs::copy(source, target)?;
    }
    verify(target, checksum)
}

fn quantize(binary: &Path, directory: &Path, head: &str) -> Result<()> {
    let mut command = Command::new(binary);
    command
        .args(["quantize", "--model-dir"])
        .arg(directory)
        .args(["--model-variant", head, "--force"]);
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIGASTT_") {
            command.env_remove(key);
        }
    }
    let mut child = command.spawn()?;
    let deadline = Instant::now() + Duration::from_secs(600);
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "quantization failed: {status}");
            return Ok(());
        }
        if Instant::now() >= deadline {
            child.kill()?;
            child.wait()?;
            anyhow::bail!("quantization timed out");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn source_encoder(head: &str) -> String {
    format!("v3_{head}_encoder.onnx")
}
fn int8_encoder(head: &str) -> String {
    format!("v3_{head}_encoder_int8.onnx")
}

fn prepare_head(binary: &Path, root: &Path, head: &str, manifest: &Manifest) -> Result<()> {
    let recipe = &manifest.heads[head];
    ensure!(
        matches!(head, "rnnt" | "e2e_rnnt"),
        "unexpected head: {head}"
    );
    let candidate = root.join("candidate").join(head);
    let baseline = root.join("baseline").join(head);
    fs::create_dir_all(&candidate)?;
    fs::create_dir_all(&baseline)?;
    let source_name = source_encoder(head);
    let encoder = int8_encoder(head);
    for (name, checksum) in &recipe.source_files {
        ensure!(
            Path::new(name)
                .file_name()
                .is_some_and(|part| part == name.as_str()),
            "invalid source filename"
        );
        fetch(
            &format!("{}/{name}", manifest.source_repo),
            &candidate.join(name),
            checksum,
        )?;
        if name != &source_name {
            copy_verified(&candidate.join(name), &baseline.join(name), checksum)?;
        }
    }
    fetch(
        &format!("{}/{encoder}", manifest.baseline_release),
        &baseline.join(&encoder),
        &recipe.baseline_encoder_sha256,
    )?;
    quantize(binary, &candidate, head)?;
    verify(&candidate.join(encoder), &recipe.candidate_encoder_sha256)
}

fn release_files(head: &str, recipe: &Recipe) -> BTreeMap<String, String> {
    let mut files = recipe.source_files.clone();
    files.remove(&source_encoder(head));
    files.insert(int8_encoder(head), recipe.candidate_encoder_sha256.clone());
    files
}

fn publish(root: &Path, manifest: &Manifest) -> Result<()> {
    let dist = root.join("dist");
    fs::create_dir(&dist)?;
    let mut sums = Vec::new();
    for (head, recipe) in &manifest.heads {
        for (name, checksum) in release_files(head, recipe) {
            let source = root.join("candidate").join(head).join(&name);
            fs::copy(source, dist.join(&name))?;
            verify(&dist.join(&name), &checksum)?;
            sums.push(format!("{checksum}  {name}\n"));
        }
    }
    sums.sort();
    fs::write(dist.join("SHA256SUMS.txt"), sums.concat())?;
    Ok(())
}

pub fn prepare(binary: &Path, root: &Path, manifest_path: &Path) -> Result<String> {
    let manifest: Manifest = serde_json::from_reader(fs::File::open(manifest_path)?)?;
    let binary = absolute(binary)?;
    let root: PathBuf = absolute(root)?;
    for head in manifest.heads.keys() {
        prepare_head(&binary, &root, head, &manifest)?;
    }
    publish(&root, &manifest)?;
    Ok(manifest.tag)
}

#[cfg(test)]
mod tests;
