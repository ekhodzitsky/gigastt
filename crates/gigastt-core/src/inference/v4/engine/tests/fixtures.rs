//! Frozen input and output files shared by the v4 recognition tests.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value[key]
        .as_str()
        .with_context(|| format!("missing string {key}"))
}

pub fn number(value: &Value, key: &str) -> Result<usize> {
    Ok(usize::try_from(
        value[key]
            .as_u64()
            .with_context(|| format!("missing integer {key}"))?,
    )?)
}

pub fn digest(bytes: &[u8]) -> String {
    crate::sha256::hex_lower(&Sha256::digest(bytes))
}

pub fn read_floats(path: &Path, sha: &str) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    ensure!(digest(&bytes) == sha, "input SHA-256 mismatch");
    let (chunks, remainder) = bytes.as_chunks::<4>();
    ensure!(remainder.is_empty(), "unaligned float input");
    let data: Vec<f32> = chunks.iter().map(|b| f32::from_le_bytes(*b)).collect();
    ensure!(data.iter().all(|x| x.is_finite()), "nonfinite reference");
    Ok(data)
}

pub fn asset(value: &Value) -> Result<Vec<f32>> {
    read_floats(Path::new(string(value, "path")?), string(value, "sha256")?)
}

pub fn write_floats(path: &Path, data: &[f32]) -> Result<Value> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(path, &bytes)?;
    Ok(json!({"path":path,"sha256":digest(&bytes),"bytes":bytes.len()}))
}
