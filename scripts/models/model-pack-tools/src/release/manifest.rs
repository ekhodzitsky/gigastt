//! Bind exact model inventories to the complete public benchmark receipt.

use super::pins::{AssetPin, Pins};
use super::{
    pins::{content_pin, read_metadata, sha_value},
    strict_json,
};
use crate::model_pack::{
    digest::digest,
    rnnt::{CATALOGUE_NAME, qualified_plan},
    supplemental::{Plan, catalogue_plan},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const RNNT: &str = "gigaam-v4-rnnt-fp32-cpu-v1";
pub const SUPPLEMENTAL: [&str; 4] = [
    "gigaam-v4-ctc-fp32-cpu-v1",
    "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1",
    "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1",
    "gigaam-v4-vad-fp32-cpu-v1",
];

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: u32,
    pub application_tag: String,
    benchmark: BenchmarkBinding,
    pub bundles: Vec<Bundle>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkBinding {
    status: String,
    matrix_sha256: String,
    report_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkReceipt {
    schema: u32,
    status: String,
    matrix_sha256: String,
    private_report_sha256: String,
    planned_actual_requests: u64,
    valid_attempt_records: u64,
    successful_requests: u64,
    failed_requests: u64,
    technical_rows_with_issues: u64,
    precision_scope: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Bundle {
    Rnnt(RnntBundle),
    Supplemental(SupplementalBundle),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RnntBundle {
    pub id: String,
    pub catalogue_sha256: String,
    pub archive: AssetPin,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SupplementalBundle {
    pub id: String,
    pub trusted_plan_sha256: String,
    pub index: AssetPin,
    pub volumes: Vec<AssetPin>,
}

impl Bundle {
    pub fn id(&self) -> &str {
        match self {
            Self::Rnnt(row) => &row.id,
            Self::Supplemental(row) => &row.id,
        }
    }
}

pub struct ReleaseSource {
    pub root: PathBuf,
    pub manifest: Manifest,
    pub raw: Vec<u8>,
    pub benchmark: Vec<u8>,
    pub pins: Pins,
}

impl ReleaseSource {
    pub fn read(root: &Path, tag: &str) -> Result<Self> {
        let raw = read_metadata(&root.join("models/v4-release-manifest.json"))?;
        let benchmark = read_metadata(&root.join("models/v4-release-benchmark.json"))?;
        let manifest = strict_json(&raw)?;
        let pins = validate_manifest(root, &manifest, &benchmark, tag)?;
        Ok(Self {
            root: root.to_owned(),
            manifest,
            raw,
            benchmark,
            pins,
        })
    }

    pub fn installer(&self) -> PathBuf {
        installer_root(&self.root)
    }
    pub fn public_key(&self) -> PathBuf {
        self.root.join("models/gigastt-release-minisign.pub")
    }
}

fn installer_root(root: &Path) -> PathBuf {
    root.join("crates/gigastt/installer")
}

fn validate_benchmark(raw: &[u8], binding: &BenchmarkBinding) -> Result<()> {
    ensure!(
        binding.status == "complete",
        "Final benchmark receipt is not complete"
    );
    sha_value(&binding.report_sha256)?;
    ensure!(
        digest(raw) == binding.report_sha256,
        "Public benchmark receipt SHA-256 mismatch"
    );
    let receipt: BenchmarkReceipt = strict_json(raw)?;
    ensure!(
        receipt.schema == 1
            && receipt.status == "COMPLETE_FROZEN_MATRIX_REPORT"
            && receipt.precision_scope == "v4_fp32_only_legacy_int8_comparison",
        "Unknown or incomplete benchmark receipt"
    );
    sha_value(&binding.matrix_sha256)?;
    sha_value(&receipt.matrix_sha256)?;
    sha_value(&receipt.private_report_sha256)?;
    ensure!(
        binding.matrix_sha256 == receipt.matrix_sha256,
        "Benchmark matrix identity mismatch"
    );
    ensure!(
        receipt.planned_actual_requests > 0
            && receipt.planned_actual_requests == receipt.valid_attempt_records
            && receipt
                .successful_requests
                .checked_add(receipt.failed_requests)
                == Some(receipt.valid_attempt_records)
            && receipt.technical_rows_with_issues <= receipt.valid_attempt_records,
        "Benchmark request accounting incomplete"
    );
    Ok(())
}

pub(crate) fn valid_tag(tag: &str) -> bool {
    let Some(tag) = tag.strip_prefix('v') else {
        return false;
    };
    let (version, suffix) = tag
        .split_once('-')
        .map_or((tag, None), |(v, s)| (v, Some(s)));
    let parts: Vec<_> = version.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        && suffix.is_none_or(|suffix| {
            !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        })
}

pub fn validate_manifest(
    root: &Path,
    manifest: &Manifest,
    benchmark: &[u8],
    tag: &str,
) -> Result<Pins> {
    ensure!(
        manifest.schema == 1 && manifest.application_tag == tag && valid_tag(tag),
        "Combined release tag/schema mismatch"
    );
    validate_benchmark(benchmark, &manifest.benchmark)?;
    ensure!(
        manifest
            .bundles
            .iter()
            .map(Bundle::id)
            .eq(std::iter::once(RNNT).chain(SUPPLEMENTAL)),
        "Missing, mixed or reordered qualified bundle inventory"
    );
    let mut pins = Pins::new();
    for bundle in &manifest.bundles {
        match bundle {
            Bundle::Rnnt(row) => validate_rnnt(root, row, &mut pins)?,
            Bundle::Supplemental(row) => validate_supplemental(root, row, &mut pins)?,
        }
    }
    ensure!(pins.len() == 12, "Duplicate model asset identity");
    Ok(pins)
}

fn validate_rnnt(root: &Path, row: &RnntBundle, pins: &mut Pins) -> Result<()> {
    sha_value(&row.catalogue_sha256)?;
    let source = root.join("models").join(CATALOGUE_NAME);
    let embedded = installer_root(root).join(CATALOGUE_NAME);
    let raw = read_metadata(&source)?;
    ensure!(
        digest(&raw) == row.catalogue_sha256 && read_metadata(&embedded)? == raw && row.id == RNNT,
        "Untrusted RNNT catalogue"
    );
    let catalogue: serde_json::Value = strict_json(&raw)?;
    ensure!(
        catalogue["id"].as_str() == Some(RNNT),
        "Untrusted RNNT catalogue"
    );
    let plan = qualified_plan(&embedded)?;
    add_pin(pins, &row.archive, &plan.archive)
}

fn validate_supplemental(root: &Path, row: &SupplementalBundle, pins: &mut Pins) -> Result<()> {
    let plan = supplemental_plan(root, &row.id)?;
    sha_value(&row.trusted_plan_sha256)?;
    ensure!(
        row.trusted_plan_sha256 == plan.trusted_plan_sha256,
        "Untrusted supplemental closure"
    );
    add_pin(pins, &row.index, &format!("{}-index.json", row.id))?;
    ensure!(
        row.volumes.len() == plan.volumes.len(),
        "Missing supplemental volume"
    );
    for (pin, volume) in row.volumes.iter().zip(&plan.volumes) {
        add_pin(pins, pin, &volume.name)?;
    }
    Ok(())
}

pub(crate) fn supplemental_plan(root: &Path, bundle: &str) -> Result<Plan> {
    let embedded = installer_root(root).join("gigaam-v4-supplemental-fp32-v1");
    catalogue_plan(bundle, &embedded)
}

fn add_pin(pins: &mut Pins, pin: &AssetPin, expected: &str) -> Result<()> {
    content_pin(pin, expected)?;
    ensure!(
        pins.insert(pin.name.clone(), pin.clone()).is_none(),
        "Duplicate model asset identity"
    );
    Ok(())
}
