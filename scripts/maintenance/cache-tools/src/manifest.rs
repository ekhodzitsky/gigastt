//! Strictly validate local manifest schemas and bounded receipt identities.
use crate::filesystem::{canonical, regular_bytes};
use anyhow::{Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

const MAX_MANIFEST: usize = 256 * 1024;
const MAX_RECEIPT: usize = 16 * 1024 * 1024;
const MAX_ALL_RECEIPTS: usize = 64 * 1024 * 1024;
const MAX_TARGETS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: u64,
    pub external_roots: Vec<String>,
    pub targets: Vec<Row>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub directory: String,
    pub owners: Vec<Owner>,
    pub phase: Phase,
    pub consumer_state: ConsumerState,
    #[serde(deserialize_with = "required_option")]
    pub ownership_receipt: Option<Receipt>,
    pub proof_receipts: Vec<Receipt>,
    #[serde(deserialize_with = "required_option")]
    pub restore_receipt: Option<Receipt>,
    pub retained_paths: Vec<String>,
}

fn required_option<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Receipt>, D::Error> {
    Option::deserialize(deserializer)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub worktree: String,
    pub revision: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Completed,
    Active,
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConsumerState {
    NoneKnown,
    Active,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, Hash, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub path: String,
    pub sha256: String,
}

pub fn absolute(value: &str) -> Result<PathBuf> {
    ensure!(
        value.starts_with('/') && !value.chars().any(|c| c < ' '),
        "invalid absolute path"
    );
    let rest = value.strip_prefix("//").unwrap_or(&value[1..]);
    if !rest.is_empty() {
        ensure!(
            !rest.split('/').any(|part| matches!(part, "" | "." | "..")),
            "path must be absolute and lexically normalized"
        );
    }
    Ok(PathBuf::from(value))
}

fn hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub fn revision(value: &str) -> bool {
    hex(value, 40) || hex(value, 64)
}

impl Receipt {
    fn validate(&self) -> Result<()> {
        absolute(&self.path)?;
        ensure!(hex(&self.sha256, 64), "invalid receipt SHA256");
        Ok(())
    }
}

impl Row {
    pub fn references(&self) -> impl Iterator<Item = &Receipt> {
        self.ownership_receipt
            .iter()
            .chain(&self.restore_receipt)
            .chain(&self.proof_receipts)
    }

    fn validate(&self) -> Result<()> {
        absolute(&self.directory)?;
        ensure!(self.owners.len() <= 8, "invalid owners");
        ensure!(self.proof_receipts.len() <= 32, "invalid proof receipts");
        ensure!(self.retained_paths.len() <= 64, "invalid retained paths");
        for owner in &self.owners {
            absolute(&owner.worktree)?;
            ensure!(revision(&owner.revision), "invalid owner revision");
        }
        for receipt in self.references() {
            receipt.validate()?;
        }
        for path in &self.retained_paths {
            absolute(path)?;
        }
        Ok(())
    }
}

impl Manifest {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema == 1, "invalid manifest schema");
        ensure!(
            self.external_roots.len() <= MAX_TARGETS && self.targets.len() <= MAX_TARGETS,
            "invalid scan scope"
        );
        for path in &self.external_roots {
            absolute(path)?;
        }
        for row in &self.targets {
            row.validate()?;
        }
        Ok(())
    }
}

pub fn read_manifest(path: &Path) -> Result<Manifest> {
    // Typed objects reject duplicate and unknown fields, including nested records.
    let manifest: Manifest = serde_json::from_slice(&regular_bytes(path, MAX_MANIFEST)?)?;
    manifest.validate()?;
    Ok(manifest)
}

pub fn verify_references<'a>(
    references: impl Iterator<Item = &'a Receipt>,
) -> HashMap<Receipt, bool> {
    let mut result = HashMap::new();
    let mut remaining = MAX_ALL_RECEIPTS;
    for reference in references {
        result
            .entry(reference.clone())
            .or_insert_with(|| verify(reference, &mut remaining).unwrap_or(false));
    }
    result
}

fn verify(reference: &Receipt, remaining: &mut usize) -> Result<bool> {
    let path = Path::new(&reference.path);
    if !canonical(path) || *remaining == 0 {
        return Ok(false);
    }
    let st = fs::symlink_metadata(path)?;
    let length = usize::try_from(st.len())?;
    if !st.is_file() || length > MAX_RECEIPT.min(*remaining - 1) {
        return Ok(false);
    }
    *remaining -= length + 1;
    let hash: String = Sha256::digest(regular_bytes(path, length)?)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(hash == reference.sha256)
}
