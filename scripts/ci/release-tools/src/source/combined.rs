//! First combined model publication requires complete, tagged benchmark receipts.
use super::{git, git_bytes, strict_json};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FIRST_COMBINED_TAG: &str = "v2.23.0";
const MANIFEST: &str = "models/v4-release-manifest.json";
const REPORT: &str = "models/v4-release-benchmark.json";
const LEGACY_MARKER: &str = "scripts/release_v4_models.py";
const NATIVE_MARKER: &str = "scripts/models/model-pack-tools/src/bin/release-v4-models.rs";
const BUNDLES: [&str; 5] = [
    "gigaam-v4-rnnt-fp32-cpu-v1",
    "gigaam-v4-ctc-fp32-cpu-v1",
    "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1",
    "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1",
    "gigaam-v4-vad-fp32-cpu-v1",
];

#[derive(Debug)]
pub struct Combined {
    pub combined_v4: bool,
    pub v4_enabled: bool,
    pub manifest_sha256: String,
}

fn present(commit: &str, path: &str) -> Result<bool> {
    Ok(git(&["ls-tree", "--name-only", commit, path])? == path)
}

/// Validate authorization and immutable source metadata before exposing v4 outputs.
pub fn combined_source(commit: &str, tag: &str, requested: bool) -> Result<Combined> {
    let enabled = present(commit, LEGACY_MARKER)? || present(commit, NATIVE_MARKER)?;
    if !enabled {
        ensure!(
            !requested
                && tag != FIRST_COMBINED_TAG
                && !present(commit, MANIFEST)?
                && !present(commit, REPORT)?,
            "combined v4 release requested or required for unsupported tagged source"
        );
    } else {
        validate_v4_feature(commit)?;
    }
    if !requested {
        ensure!(
            tag != FIRST_COMBINED_TAG,
            "first v4 release requires explicit combined_v4 authorization"
        );
        return Ok(Combined {
            combined_v4: false,
            v4_enabled: enabled,
            manifest_sha256: String::new(),
        });
    }
    ensure!(
        present(commit, MANIFEST)? && present(commit, REPORT)?,
        "combined v4 release requires final model catalogue and completed benchmark receipt"
    );
    let raw = git_bytes(&["show", &format!("{commit}:{MANIFEST}")])?;
    let report = git_bytes(&["show", &format!("{commit}:{REPORT}")])?;
    let digest = validate_combined(&raw, &report, tag)?;
    Ok(Combined {
        combined_v4: true,
        v4_enabled: true,
        manifest_sha256: digest,
    })
}

fn validate_v4_feature(commit: &str) -> Result<()> {
    let server = toml::from_str::<toml::Value>(&git(&[
        "show",
        &format!("{commit}:crates/gigastt/Cargo.toml"),
    ])?)?;
    ensure!(
        server
            .get("features")
            .and_then(|features| features.get("v4-mkl"))
            .is_some(),
        "v4-aware tagged server has no qualified optional v4 build feature"
    );
    Ok(())
}

fn exact_fields(value: &Value, fields: &[&str], label: &str) -> Result<()> {
    let object = value
        .as_object()
        .with_context(|| format!("Invalid {label} schema"))?;
    ensure!(
        object.len() == fields.len() && fields.iter().all(|key| object.contains_key(*key)),
        "Invalid {label} schema"
    );
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sha_value(value: &Value) -> Result<&str> {
    let hash = value.as_str().context("Invalid SHA-256")?;
    ensure!(crate::is_lower_hex(hash, 64), "Invalid SHA-256");
    Ok(hash)
}

fn validate_combined(raw: &[u8], report: &[u8], tag: &str) -> Result<String> {
    ensure!(
        raw.len() <= 1024 * 1024 && report.len() <= 1024 * 1024,
        "oversized combined release metadata"
    );
    let config = strict_json::parse(raw)?;
    exact_fields(
        &config,
        &["schema", "application_tag", "benchmark", "bundles"],
        "combined release",
    )?;
    ensure!(
        config["schema"].as_u64() == Some(1) && config["application_tag"].as_str() == Some(tag),
        "combined v4 catalogue is not scoped to this release tag"
    );
    let bundles = config["bundles"]
        .as_array()
        .context("combined v4 catalogue omits a qualified bundle")?;
    ensure!(
        bundles.len() == BUNDLES.len()
            && bundles
                .iter()
                .zip(BUNDLES)
                .all(|(item, id)| item["id"] == id),
        "combined v4 catalogue omits a qualified bundle"
    );
    validate_benchmark(report, &config["benchmark"])?;
    Ok(sha256(raw))
}

fn validate_benchmark(raw: &[u8], expected: &Value) -> Result<()> {
    exact_fields(
        expected,
        &["status", "matrix_sha256", "report_sha256"],
        "benchmark binding",
    )?;
    ensure!(
        expected["status"] == "complete",
        "Final benchmark receipt is not complete"
    );
    ensure!(
        sha256(raw) == sha_value(&expected["report_sha256"])?,
        "Public benchmark receipt SHA-256 mismatch"
    );
    let receipt = strict_json::parse(raw)?;
    validate_receipt_schema(&receipt)?;
    ensure!(
        receipt["schema"].as_u64() == Some(1)
            && receipt["status"] == "COMPLETE_FROZEN_MATRIX_REPORT"
            && receipt["precision_scope"] == "v4_fp32_only_legacy_int8_comparison",
        "Unknown or incomplete benchmark receipt"
    );
    ensure!(
        sha_value(&expected["matrix_sha256"])? == sha_value(&receipt["matrix_sha256"])?,
        "Benchmark matrix identity mismatch"
    );
    sha_value(&receipt["private_report_sha256"])?;
    validate_counts(&receipt)
}

fn validate_receipt_schema(receipt: &Value) -> Result<()> {
    exact_fields(
        receipt,
        &[
            "schema",
            "status",
            "matrix_sha256",
            "private_report_sha256",
            "planned_actual_requests",
            "valid_attempt_records",
            "successful_requests",
            "failed_requests",
            "technical_rows_with_issues",
            "precision_scope",
        ],
        "public benchmark receipt",
    )
}

fn validate_counts(receipt: &Value) -> Result<()> {
    let count = |key| {
        receipt[key]
            .as_u64()
            .context("Benchmark request accounting incomplete")
    };
    let planned = count("planned_actual_requests")?;
    let valid = count("valid_attempt_records")?;
    let successful = count("successful_requests")?;
    let failed = count("failed_requests")?;
    let issues = count("technical_rows_with_issues")?;
    ensure!(
        planned > 0
            && planned == valid
            && successful.checked_add(failed) == Some(planned)
            && issues <= valid,
        "Benchmark request accounting incomplete"
    );
    Ok(())
}
