//! Small, checked metadata accessors used by both trusted catalogue formats.

use crate::model_pack::filesystem::regular_reader;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{io::Read, path::Path};

pub(crate) fn text<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("Missing string field {key}"))
}

pub(crate) fn number(row: &Value, key: &str) -> Result<u64> {
    row.get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("Missing integer field {key}"))
}

pub(crate) fn object(value: &Value) -> Result<&serde_json::Map<String, Value>> {
    value.as_object().context("Expected metadata object")
}

pub(crate) fn exact_fields(row: &Value, fields: &[&str]) -> Result<()> {
    let row = object(row)?;
    ensure!(
        row.len() == fields.len() && fields.iter().all(|field| row.contains_key(*field)),
        "Unexpected metadata fields"
    );
    Ok(())
}

pub(crate) fn read_small(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    regular_reader(path)?
        .take(cap as u64 + 1)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() <= cap,
        "Metadata exceeds size cap: {}",
        path.display()
    );
    Ok(data)
}

pub fn canonical_json(value: &Value) -> Result<Vec<u8>> {
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    let mut bytes = serde_json::to_vec(&sorted)?;
    bytes.push(b'\n');
    Ok(bytes)
}
