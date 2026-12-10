//! Verify the pinned Android runtime API and required archive libraries.

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::Value;
use std::{fs::File, io::Read, path::Path};
use zip::ZipArchive;

const ABIS: [&str; 3] = ["arm64-v8a", "armeabi-v7a", "x86_64"];

fn requested_api(metadata: &Value) -> Result<u32> {
    let packages = metadata["packages"]
        .as_array()
        .context("missing packages")?;
    let ids: Vec<_> = packages
        .iter()
        .filter(|package| package["name"] == "ort-sys")
        .collect();
    ensure!(ids.len() == 1, "expected exactly one ort-sys dependency");
    let nodes = metadata["resolve"]["nodes"]
        .as_array()
        .context("missing resolved ort-sys features")?;
    let id = ids[0]["id"].as_str().context("missing ort-sys id")?;
    let nodes: Vec<_> = nodes.iter().filter(|node| node["id"] == id).collect();
    ensure!(nodes.len() == 1, "missing resolved ort-sys features");
    let feature = Regex::new(r"^api-([0-9]+)$")?;
    let mut requested = 17;
    for value in nodes[0]["features"]
        .as_array()
        .context("missing resolved ort-sys features")?
    {
        let Some(matched) = feature.captures(value.as_str().context("invalid feature")?) else {
            continue;
        };
        requested = requested.max(matched[1].parse()?);
    }
    Ok(requested)
}

fn pin_version(pin: &Value) -> Result<(u32, &str)> {
    let error = || "invalid Android runtime version/checksum pin";
    let version = pin["version"].as_str().with_context(error)?;
    let checksum = pin["sha256"].as_str().with_context(error)?;
    let pattern = Regex::new(r"^1\.([0-9]+)\.[0-9]+$")?;
    let provided = pattern.captures(version).with_context(error)?[1].parse()?;
    ensure!(
        Regex::new(r"^[0-9a-f]{64}$")?.is_match(checksum),
        "{}",
        error()
    );
    Ok((provided, checksum))
}

fn check_archive(path: &Path, checksum: &str, provided: u32) -> Result<()> {
    ensure!(
        crate::file_digest(path)? == checksum,
        "Android runtime archive checksum mismatch"
    );
    let mut archive = ZipArchive::new(File::open(path)?)?;
    let mut header = String::new();
    archive
        .by_name("headers/onnxruntime_c_api.h")?
        .read_to_string(&mut header)?;
    let pattern = Regex::new(r"(?m)^#define ORT_API_VERSION ([0-9]+)\s*$")?;
    let header_api = pattern
        .captures(&header)
        .and_then(|matched| matched[1].parse::<u32>().ok());
    ensure!(
        header_api == Some(provided),
        "Android runtime header API disagrees with pin"
    );
    for abi in ABIS {
        let name = format!("jni/{abi}/libonnxruntime.so");
        let mut library = archive
            .by_name(&name)
            .with_context(|| format!("Android runtime archive missing {abi}"))?;
        let mut magic = [0; 4];
        ensure!(
            library.read_exact(&mut magic).is_ok() && magic == *b"\x7fELF",
            "Android runtime library for {abi} is not ELF"
        );
    }
    Ok(())
}

/// Return the resolved Rust API, rejecting mismatched metadata, pins or AARs.
pub fn check(metadata: &Value, pin: &Value, aar: Option<&Path>) -> Result<u32> {
    let requested = requested_api(metadata)?;
    let (provided, checksum) = pin_version(pin)?;
    ensure!(
        requested <= provided,
        "Rust requires API {requested}, Android runtime provides API {provided}"
    );
    if let Some(path) = aar {
        check_archive(path, checksum, provided)?;
    }
    Ok(requested)
}
