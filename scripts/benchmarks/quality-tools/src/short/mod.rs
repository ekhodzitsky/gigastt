//! Validate exact short-form evidence, including frozen scorer and scoped approvals.
mod canonical;
mod validate;

use crate::{RELEASE, SHORT_MANIFEST, digest_bytes, read_json};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
pub struct Manifest {
    pub samples: Vec<Sample>,
}

#[derive(Deserialize)]
pub struct Sample {
    pub filename: PathBuf,
    pub reference: String,
}

pub fn check_repository(root: &Path) -> Result<Vec<String>> {
    let release: Value = read_json(&root.join(RELEASE))?;
    let path = release["short_form_evidence"]
        .as_str()
        .context("short_form_evidence")?;
    let report = read_json(&root.join(path))?;
    check(&report, &root.join(SHORT_MANIFEST), &release)
}

pub fn check(report: &Value, manifest_path: &Path, release: &Value) -> Result<Vec<String>> {
    let bytes = fs::read(manifest_path)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    let references = references(&manifest)?;
    validate::corpus(report, &manifest, &references, &digest_bytes(&bytes))?;
    let heads = release["heads"]
        .as_object()
        .context("missing release heads")?;
    let mut failures = Vec::new();
    for (head, recipe) in heads {
        let baseline = validate::arm(report, &references, head, ("baseline", recipe))?;
        let candidate = validate::arm(report, &references, head, ("candidate", recipe))?;
        if candidate > baseline && !approved(report, release, head, (baseline, candidate))? {
            failures.push(format!(
                "{head}: Golos word errors increased from {baseline} to {candidate}"
            ));
        }
    }
    Ok(failures)
}

pub fn references(manifest: &Manifest) -> Result<BTreeMap<String, String>> {
    let mut references = BTreeMap::new();
    for sample in &manifest.samples {
        if crate::normalize::is_blank(&sample.reference) {
            continue;
        }
        let name = sample
            .filename
            .to_str()
            .context("invalid filename")?
            .to_owned();
        ensure!(
            references.insert(name, sample.reference.clone()).is_none(),
            "incomplete or mismatched short-form corpus"
        );
    }
    ensure!(
        !references.is_empty(),
        "incomplete or mismatched short-form corpus"
    );
    Ok(references)
}

/// Same ASCII, sorted evidence serialization as the original approval script.
pub fn evidence_digest(report: &Value, head: &str) -> Result<String> {
    let evidence = json!({
        "manifest_sha256": report["manifest_sha256"],
        "audio_sha256": report["audio_sha256"],
        "models": report["models"][head],
        "transcripts": {
            "baseline": report["results"][head]["baseline"]["details"],
            "candidate": report["results"][head]["candidate"]["details"],
        },
    });
    Ok(digest_bytes(&canonical::python_json(&evidence)?))
}

fn approved(report: &Value, release: &Value, head: &str, counts: (u64, u64)) -> Result<bool> {
    let approval = &release["short_form_transition"][head];
    let (baseline, candidate) = counts;
    let Some(pin) = approval["evidence_sha256"].as_str() else {
        return Ok(false);
    };
    Ok(pin == evidence_digest(report, head)?
        && approval["baseline_errors"].as_u64() == Some(baseline)
        && approval["max_candidate_errors"]
            .as_u64()
            .is_some_and(|max| candidate <= max))
}
pub use validate::scores;

mod measurement;
pub use measurement::{Options, run};
