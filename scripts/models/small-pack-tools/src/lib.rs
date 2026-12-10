//! Build and install the pinned standalone selective-precision multilingual model pack.
use anyhow::{Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

mod archive;
mod digest;
mod download;
mod filesystem;
pub mod smoke;
use archive::{Payload, unpack_verified, write_archive};
use digest::{archive_digest, expected_digest};
use filesystem::{Destination, ensure_absent, parent, write_new};

pub use download::download_archive;
pub const ENCODER: &str = "multilingual_small_selective.int8.onnx";
pub const VOCAB: &str = "multilingual_vocab.txt";
pub const RUNTIME_FILES: [&str; 3] = [ENCODER, VOCAB, "manifest.toml"];
pub const MANIFEST: &str = "architecture = \"ml_ctc\"\n[files]\nencoder = \"multilingual_small_selective.int8.onnx\"\nencoder_int8 = \"multilingual_small_selective.int8.onnx\"\nvocab = \"multilingual_vocab.txt\"\n";
pub const ENCODER_SHA: &str = "18fa5fab6ece0123d7813f7abc8da129530f6d1a7da17c85c4b3948f27b8e3e0";
pub const VOCAB_SHA: &str = "4d130287892e1099fedfb3f93c4b4cf8a263151158801680b28977d1be4133f4";
pub const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;

fn member_limit(name: &str) -> Result<u64> {
    match name {
        ENCODER => Ok(512 * 1024 * 1024),
        VOCAB => Ok(1024 * 1024),
        "manifest.toml" => Ok(64 * 1024),
        "SHA256SUMS" => Ok(4096),
        _ => anyhow::bail!("Unexpected archive member"),
    }
}

pub struct Pins {
    pub encoder: String,
    pub vocab: String,
}

impl Default for Pins {
    fn default() -> Self {
        Self {
            encoder: ENCODER_SHA.to_owned(),
            vocab: VOCAB_SHA.to_owned(),
        }
    }
}

fn payloads(encoder: &Path, vocab: &Path, pins: &Pins) -> Result<Vec<Payload>> {
    let mut runtime = vec![
        Payload::pinned_file(ENCODER, encoder, &pins.encoder)?,
        Payload::pinned_file(VOCAB, vocab, &pins.vocab)?,
        Payload::from_bytes("manifest.toml", MANIFEST.as_bytes().to_vec()),
    ];
    runtime.sort_by_key(|payload| payload.name);
    let checksums = runtime
        .iter()
        .map(|payload| format!("{}  {}\n", payload.sha256, payload.name))
        .collect::<String>();
    runtime.push(Payload::from_bytes("SHA256SUMS", checksums.into_bytes()));
    runtime.sort_by_key(|payload| payload.name);
    Ok(runtime)
}

fn sidecar_path(output: &Path) -> Result<PathBuf> {
    let name = output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid archive basename"))?;
    ensure!(!name.contains(['\r', '\n']), "Invalid archive basename");
    Ok(output.with_file_name(format!("{name}.sha256")))
}

/// Build the production pack from the exact pinned encoder and vocabulary digests.
pub fn build_archive(encoder: &Path, vocab: &Path, output: &Path) -> Result<String> {
    build_archive_with_pins(encoder, vocab, output, &Pins::default())
}

fn build_archive_with_pins(
    encoder: &Path,
    vocab: &Path,
    output: &Path,
    pins: &Pins,
) -> Result<String> {
    let payloads = payloads(encoder, vocab, pins)?;
    let sidecar = sidecar_path(output)?;
    ensure_absent(output)?;
    ensure_absent(&sidecar)?;
    fs::create_dir_all(parent(output))?;
    let workspace = tempfile::Builder::new()
        .prefix(".small-pack-build-")
        .tempdir_in(parent(output))?;
    let mut temporary = tempfile::NamedTempFile::new_in(workspace.path())?;
    write_archive(temporary.as_file_mut(), &payloads)?;
    temporary.as_file().sync_all()?;
    let checksum = archive_digest(temporary.as_file_mut(), MAX_ARCHIVE_BYTES)?;
    let verify = tempfile::tempdir_in(workspace.path())?;
    unpack_verified(temporary.path(), &checksum, verify.path())?;
    let prepared_sidecar = workspace.path().join("checksum");
    let name = output
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    write_new(
        &prepared_sidecar,
        format!("{checksum}  {name}\n").as_bytes(),
    )?;
    // Existing paths cannot be overwritten. Prepare both files before exposing either name.
    fs::hard_link(temporary.path(), output)?;
    fs::hard_link(&prepared_sidecar, sidecar)?;
    Ok(checksum)
}

/// Verify into a sibling temporary directory and publish with one atomic rename.
pub fn install_archive(archive: &Path, expected: &str, destination: &Path) -> Result<PathBuf> {
    let expected = expected_digest(expected)?;
    let target = Destination::new(destination)?;
    unpack_verified(archive, &expected, target.staging())?;
    target.publish()
}

/// Download only by HTTPS into a private temporary directory, then install as a local pack.
pub fn install_url(url: &str, expected: &str, destination: &Path) -> Result<PathBuf> {
    let expected = expected_digest(expected)?;
    let directory = tempfile::Builder::new()
        .prefix("gigastt-pack-download-")
        .tempdir()?;
    let archive = directory.path().join("pack.tar.gz");
    download_archive(url, &archive)?;
    install_archive(&archive, &expected, destination)
}

#[cfg(test)]
mod tests;
