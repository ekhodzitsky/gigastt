//! Restore exactly the first pinned manifest recording per language and condition.
use crate::{digest_bytes, read_json};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub struct Input {
    pub identity: Value,
    pub payload: Vec<u8>,
    pub duration: f64,
}

pub fn samples(root: &Path) -> Result<Vec<Input>> {
    let mut rows = Vec::new();
    for language in ["ru", "en", "kk", "ky", "uz"] {
        for condition in ["original", "alaw", "mulaw"] {
            rows.push(sample(root, language, condition)?);
        }
    }
    Ok(rows)
}

fn sample(root: &Path, language: &str, condition: &str) -> Result<Input> {
    let manifest = manifest_path(root, language, condition);
    let value: Value = read_json(&manifest)?;
    let row = &value["samples"][0];
    let source = PathBuf::from(row["path"].as_str().context("sample path")?);
    let path = if source.is_absolute() {
        source
    } else {
        manifest.parent().context("manifest parent")?.join(source)
    };
    let payload = fs::read(&path)?;
    let checksum = row["sha256"].as_str().context("sample checksum")?;
    ensure!(
        digest_bytes(&payload) == checksum,
        "Audio hash mismatch: {}",
        path.display()
    );
    let duration = row["duration_s"].as_f64().context("sample duration")?;
    ensure!(
        duration > 0.0 && duration.is_finite(),
        "invalid sample duration"
    );
    ensure!(row["id"].is_string(), "sample id");
    let identity = json!({"id":row["id"],"language":language,"condition":condition,
        "duration_s":row["duration_s"],"sha256":checksum});
    Ok(Input {
        identity,
        payload,
        duration,
    })
}

fn manifest_path(root: &Path, language: &str, condition: &str) -> PathBuf {
    let (folder, name) = if condition == "original" {
        (
            "multilingual_1000_20261001",
            format!("{language}_manifest.json"),
        )
    } else {
        (
            "multilingual_telephony_20261001",
            format!("{language}_{condition}_manifest.json"),
        )
    };
    root.join("benchmark/results/multilingual")
        .join(folder)
        .join("manifests")
        .join(name)
}
