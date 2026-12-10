//! Require exactly one source-locked benchmark executable per role and target.

use crate::{CASES, binary_hash, resolve_path};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct Artifact {
    pub path: PathBuf,
    pub sha256: String,
}

pub type Binaries = BTreeMap<(String, String), Artifact>;

fn field<'a>(value: &'a Value, name: &str) -> Result<&'a Value> {
    value
        .get(name)
        .with_context(|| format!("missing provenance field: {name}"))
}

fn string<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    field(value, name)?
        .as_str()
        .with_context(|| format!("invalid provenance field: {name}"))
}

fn artifact(record: &Value, target: &str, side: &str) -> Result<Artifact> {
    let rows = field(record, "executables")?
        .as_array()
        .context("invalid executable inventory")?;
    let mut matches = Vec::new();
    for row in rows {
        if field(row, "kind")? == &json!(["bench"]) && field(row, "target")? == target {
            matches.push(row);
        }
    }
    ensure!(
        matches.len() == 1,
        "expected one {side}/{target} benchmark executable"
    );
    let selected = matches[0];
    let path = PathBuf::from(string(selected, "path")?);
    let sha256 = string(selected, "sha256")?.to_owned();
    let target_dir = Path::new(string(record, "target_dir")?);
    ensure!(
        resolve_path(&path)?.starts_with(resolve_path(target_dir)?),
        "{side}/{target} executable outside recorded target directory"
    );
    ensure!(
        binary_hash(&path)? == sha256,
        "{side}/{target} executable hash mismatch"
    );
    Ok(Artifact { path, sha256 })
}

pub fn validated_binaries(provenance: &Value) -> Result<Binaries> {
    let mut binaries = Binaries::new();
    for side in ["base", "candidate"] {
        let record = field(provenance, side)?;
        for (target, _) in CASES {
            binaries.insert(
                (side.to_owned(), target.to_owned()),
                artifact(record, target, side)?,
            );
        }
    }
    Ok(binaries)
}
