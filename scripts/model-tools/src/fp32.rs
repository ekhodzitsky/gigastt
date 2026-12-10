//! Install the pinned E2E FP32 pack atomically, never exposing partial models.
use crate::{absolute, copy_bounded, download, present, verify};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    fs::File,
    path::{Path, PathBuf},
};

pub const REVISION: &str = "322c3b29492673eb7d0b434bfa9dfb8653e34d02";
const BASE: &str = "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve";
pub const MANIFEST: &str = r#"architecture = "e2e_rnnt"
precision = "fp32"

[files]
encoder = "v3_e2e_rnnt_encoder.onnx"
decoder = "v3_e2e_rnnt_decoder.onnx"
joint = "v3_e2e_rnnt_joint.onnx"
vocab = "v3_e2e_rnnt_vocab.txt"
"#;

pub struct Pin<'a> {
    pub name: &'a str,
    pub bytes: u64,
    pub sha256: &'a str,
}

pub const PINS: &[Pin] = &[
    Pin {
        name: "v3_e2e_rnnt_encoder.onnx",
        bytes: 885084534,
        sha256: "cd60b3764a832e8560ae6d3ad0b10adc1a42ffae412b9476f25620aae4f4a508",
    },
    Pin {
        name: "v3_e2e_rnnt_decoder.onnx",
        bytes: 4599910,
        sha256: "7b0a16d67fd2cb37061decc93c69e364a9ab27afee3c57495d55b1c974cf7231",
    },
    Pin {
        name: "v3_e2e_rnnt_joint.onnx",
        bytes: 2712896,
        sha256: "602ff7017a93311aad34df1437c8d7f49911353c13d6eae7a6ee7b041339465c",
    },
    Pin {
        name: "v3_e2e_rnnt_vocab.txt",
        bytes: 13354,
        sha256: "39abae20e692998290c574e606f11a9edef2902a1995463fcff63d1490cf22b7",
    },
];

fn stage_file(
    staging: &Path,
    source: Option<&Path>,
    pin: &Pin,
    fetch: &impl Fn(&str, &Path, u64) -> Result<()>,
) -> Result<()> {
    let output = staging.join(pin.name);
    if let Some(directory) = source {
        copy_bounded(File::open(directory.join(pin.name))?, &output, pin.bytes)?;
    } else {
        let url = format!("{BASE}/{REVISION}/{}", pin.name);
        fetch(&url, &output, pin.bytes)?;
        ensure!(
            fs::metadata(&output)?.len() == pin.bytes,
            "Unexpected size: {}",
            pin.name
        );
    }
    verify(&output, pin.sha256)
}

pub fn install(destination: &Path, source_dir: Option<&Path>, pins: &[Pin]) -> Result<PathBuf> {
    install_with(destination, source_dir, pins, download)
}

fn install_with(
    destination: &Path,
    source_dir: Option<&Path>,
    pins: &[Pin],
    fetch: impl Fn(&str, &Path, u64) -> Result<()>,
) -> Result<PathBuf> {
    let destination = absolute(destination)?;
    ensure!(
        !present(&destination)?,
        "Destination must not exist: {}",
        destination.display()
    );
    let parent = destination.parent().context("destination has no parent")?;
    fs::create_dir_all(parent)?;
    let temporary = tempfile::Builder::new()
        .prefix(".gigastt-fp32-")
        .tempdir_in(parent)?;
    let staging = temporary.path().join("pack");
    fs::create_dir(&staging)?;
    let source = source_dir.map(absolute).transpose()?;
    for pin in pins {
        stage_file(&staging, source.as_deref(), pin, &fetch)?;
    }
    fs::write(staging.join("manifest.toml"), MANIFEST)?;
    ensure!(
        !present(&destination)?,
        "Destination appeared during installation: {}",
        destination.display()
    );
    fs::rename(staging, &destination)?;
    Ok(destination)
}

#[cfg(test)]
mod tests;
