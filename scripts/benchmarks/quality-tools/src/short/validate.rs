//! Verify corpus identity, exact model files, every transcript score and aggregate.
use super::Manifest;
use crate::{alignment::distance, normalize};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn corpus(
    report: &Value,
    manifest: &Manifest,
    references: &BTreeMap<String, String>,
    hash: &str,
) -> Result<()> {
    let samples = references.len();
    let audio = report["audio_sha256"]
        .as_object()
        .context("incomplete or mismatched short-form corpus")?;
    let audio_names: BTreeSet<_> = audio.keys().map(String::as_str).collect();
    let reference_names: BTreeSet<_> = references.keys().map(String::as_str).collect();
    ensure!(
        report["schema"].as_u64() == Some(1)
            && report["wer_unit"] == "fraction"
            && report["manifest_sha256"] == hash
            && report["samples"].as_u64() == Some(samples as u64)
            && report["nominal_samples"].as_u64() == Some(manifest.samples.len() as u64)
            && report["skipped_empty_references"].as_u64()
                == Some((manifest.samples.len() - samples) as u64)
            && audio_names == reference_names
            && audio.values().all(valid_hash),
        "incomplete or mismatched short-form corpus"
    );
    Ok(())
}

fn valid_hash(value: &Value) -> bool {
    value.as_str().is_some_and(|hash| {
        hash.len() == 64
            && hash
                .bytes()
                .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
    })
}

fn expected_files(recipe: &Value, head: &str, arm: &str) -> Result<Map<String, Value>> {
    let source = recipe["source_files"].as_object().context("source_files")?;
    let mut expected = source.clone();
    expected.remove(&format!("v3_{head}_encoder.onnx"));
    let hash = &recipe[format!("{arm}_encoder_sha256")];
    ensure!(valid_hash(hash), "invalid encoder checksum");
    expected.insert(format!("v3_{head}_encoder_int8.onnx"), hash.clone());
    Ok(expected)
}

pub(super) fn arm(
    report: &Value,
    references: &BTreeMap<String, String>,
    head: &str,
    args: (&str, &Value),
) -> Result<u64> {
    let (arm, recipe) = args;
    let label = format!("{head}/{arm}");
    let expected = expected_files(recipe, head, arm)?;
    ensure!(
        report["models"][head][arm]["files"] == Value::Object(expected),
        "{label}: evidence does not measure the proposed model files"
    );
    let result = &report["results"][head][arm];
    let rows = result["details"]
        .as_array()
        .context("incomplete or duplicate transcripts")?;
    let ids = rows
        .iter()
        .map(|row| row["file"].as_str())
        .collect::<Option<BTreeSet<_>>>()
        .context("missing transcript file")?;
    let names: BTreeSet<_> = references.keys().map(String::as_str).collect();
    ensure!(
        ids == names && ids.len() == rows.len(),
        "{label}: incomplete or duplicate transcripts"
    );
    let errors = score_arm(result, references, &label, false)?;
    score_arm(result, references, &label, true)?;
    Ok(errors)
}

fn score_arm(
    result: &Value,
    references: &BTreeMap<String, String>,
    label: &str,
    raw: bool,
) -> Result<u64> {
    let prefix = if raw { "raw_" } else { "" };
    let errors_key = format!("{prefix}errors");
    let words_key = format!("{prefix}reference_words");
    let mut errors = 0;
    let mut words = 0;
    for row in result["details"].as_array().context("details")? {
        let name = row["file"].as_str().context("file")?;
        let text = row["text"].as_str().context("text")?;
        let reference = references.get(name).context("unknown reference")?;
        let (edits, count) = scores(reference, text, raw)?;
        ensure!(
            row[&errors_key].as_u64() == Some(edits) && row[&words_key].as_u64() == Some(count),
            "{label}/{name}: saved scores disagree with transcript"
        );
        errors += edits;
        words += count;
    }
    let wer = result[format!("{prefix}wer")]
        .as_f64()
        .context("invalid WER")?;
    let expected = errors as f64 / words as f64;
    ensure!(
        words > 0
            && result[&errors_key].as_u64() == Some(errors)
            && result[&words_key].as_u64() == Some(words)
            && isclose(wer, expected),
        "{label}: incorrect aggregate score"
    );
    Ok(errors)
}

fn isclose(left: f64, right: f64) -> bool {
    left.is_finite()
        && right.is_finite()
        && (left - right).abs() <= (1e-9 * left.abs().max(right.abs())).max(1e-12)
}

pub fn scores(reference: &str, hypothesis: &str, raw: bool) -> Result<(u64, u64)> {
    let (reference, hypothesis) = if raw {
        (normalize::raw(reference), normalize::raw(hypothesis))
    } else {
        (
            normalize::normalized(reference)?,
            normalize::normalized(hypothesis)?,
        )
    };
    Ok((distance(&reference, &hypothesis), reference.len() as u64))
}
