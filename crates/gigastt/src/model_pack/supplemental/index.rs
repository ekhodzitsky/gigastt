//! Canonical signed index and exact volume identity validation.

use super::{catalogue::INDEX_CAP, plan::Plan};
use crate::model_pack::{
    catalogue::canonical_json,
    digest::{MAX_ARCHIVE_BYTES, digest, expected_digest},
    filesystem::{Verification, regular_reader, verify_signature},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::{Read, Seek},
    path::Path,
};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    pub schema: u32,
    pub bundle: String,
    pub trusted_plan_sha256: String,
    pub volumes: Vec<VolumeRow>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeRow {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

pub fn encode_index(plan: &Plan, rows: Vec<VolumeRow>) -> Result<Vec<u8>> {
    let index = Index {
        schema: 1,
        bundle: plan.bundle.clone(),
        trusted_plan_sha256: plan.trusted_plan_sha256.clone(),
        volumes: rows,
    };
    canonical_json(&serde_json::to_value(index)?)
}

pub fn read_index(plan: &Plan, path: &Path, pin: &Verification<'_>) -> Result<Index> {
    let mut stream = regular_reader(path)?;
    let raw = bounded_index(&mut stream)?;
    ensure!(
        digest(&raw) == expected_digest(pin.sha256)?,
        "Bundle index size or SHA-256 mismatch"
    );
    if let Some(signature) = pin.signature {
        stream.rewind()?;
        verify_signature(&stream, signature)?;
        stream.rewind()?;
        ensure!(
            bounded_index(&mut stream)? == raw,
            "Index changed during signature verification"
        );
    }
    let index: Index = serde_json::from_slice(&raw)?;
    validate_index(plan, &index)?;
    ensure!(
        canonical_json(&serde_json::to_value(&index)?)? == raw,
        "Bundle index is not canonical"
    );
    Ok(index)
}

fn bounded_index(stream: &mut impl Read) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    stream.take(INDEX_CAP as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= INDEX_CAP,
        "Bundle index size or SHA-256 mismatch"
    );
    Ok(bytes)
}

fn validate_index(plan: &Plan, index: &Index) -> Result<()> {
    ensure!(
        index.schema == 1
            && index.bundle == plan.bundle
            && index.trusted_plan_sha256 == plan.trusted_plan_sha256
            && index.volumes.len() == plan.volumes.len(),
        "Unexpected bundle index schema, identity or volume count"
    );
    for (row, volume) in index.volumes.iter().zip(&plan.volumes) {
        ensure!(
            row.name == volume.name
                && row.bytes > 0
                && row.bytes <= MAX_ARCHIVE_BYTES
                && expected_digest(&row.sha256)? == row.sha256,
            "Invalid or reordered volume index row"
        );
    }
    Ok(())
}
