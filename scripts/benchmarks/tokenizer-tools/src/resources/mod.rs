//! Verify and record the original bounded resource and phase receipts.
use crate::{exact_object, json_file, json_lines};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub const MAX_SECONDS: f64 = 20.0 * 60.0;
pub const SESSION_TIMEOUT: f64 = 540.0;
pub const MAX_BYTES: u64 = 12 * 2u64.pow(30);
pub const MIN_FREE: u64 = 3 * 2u64.pow(30);
pub const MARGIN: u64 = 256 * 2u64.pow(20);

#[cfg(target_os = "linux")]
pub mod guard;

fn seconds(value: &Value) -> Result<f64> {
    let n = value.as_f64().context("invalid tokenizer seconds")?;
    ensure!(
        n.is_finite() && (0.0..=MAX_SECONDS).contains(&n),
        "invalid tokenizer resource observation"
    );
    Ok(n)
}

fn validate_error(row: &Value) -> Result<()> {
    ensure!(
        exact_object(
            row,
            &["du_error", "du_exit", "partial_stdout", "attempt", "target"]
        ) && row["du_exit"].as_i64().is_some()
            && matches!(row["attempt"].as_u64(), Some(0..=2))
            && ["du_error", "partial_stdout", "target"]
                .iter()
                .all(|key| row[*key].is_string()),
        "invalid tokenizer resource error receipt"
    );
    Ok(())
}

fn validate_sample(row: &Value) -> Result<()> {
    ensure!(
        exact_object(row, &["seconds", "free", "target_bytes"])
            && row["free"].as_u64().is_some_and(|free| free >= MIN_FREE)
            && row["target_bytes"]
                .as_u64()
                .is_some_and(|size| size <= MAX_BYTES),
        "invalid tokenizer resource observation"
    );
    seconds(&row["seconds"])?;
    Ok(())
}

pub fn summary(rows: &[Value]) -> Result<Value> {
    let observed = rows
        .iter()
        .filter(|row| row.get("target_bytes").is_some())
        .collect::<Vec<_>>();
    let max_bytes = observed
        .iter()
        .filter_map(|row| row["target_bytes"].as_u64())
        .max();
    let min_free = observed.iter().filter_map(|row| row["free"].as_u64()).min();
    let mut gaps = Vec::new();
    for pair in observed.windows(2) {
        let [a, b] = pair else { unreachable!() };
        gaps.push(
            b["seconds"].as_f64().context("invalid resource time")?
                - a["seconds"].as_f64().context("invalid resource time")?,
        );
    }
    let max_gap = gaps.into_iter().max_by(f64::total_cmp);
    Ok(
        json!({"max_sampled_target_bytes":max_bytes,"min_sampled_free":min_free,
        "max_sampled_gap_seconds":max_gap}),
    )
}

pub fn validate_resources(output: &Path) -> Result<f64> {
    let terminal = json_file(&output.join("terminal-resource.json"))?;
    ensure!(
        terminal["terminal_error"].is_null() && terminal.get("terminal_snapshot_error").is_none(),
        "tokenizer resource measurement did not complete"
    );
    let rows = json_lines(&output.join("resource-samples.jsonl"))?;
    let mut measured = Vec::new();
    for row in &rows {
        if row.get("target_bytes").is_some() {
            validate_sample(row)?;
            measured.push(row);
        } else {
            validate_error(row)?;
        }
    }
    let last = measured
        .last()
        .context("missing tokenizer resource samples")?;
    ensure!(
        terminal["final"] == **last,
        "missing tokenizer resource samples"
    );
    check_summary(&terminal, &rows)?;
    for pair in measured.windows(2) {
        ensure!(
            seconds(&pair[0]["seconds"])? <= seconds(&pair[1]["seconds"])?,
            "inconsistent tokenizer resource receipt"
        );
    }
    seconds(&last["seconds"])
}

fn check_summary(terminal: &Value, rows: &[Value]) -> Result<()> {
    let summary = summary(rows)?;
    for key in ["max_sampled_target_bytes", "min_sampled_free"] {
        ensure!(
            terminal[key] == summary[key],
            "inconsistent tokenizer resource receipt"
        );
    }
    let expected = &summary["max_sampled_gap_seconds"];
    let actual = &terminal["max_sampled_gap_seconds"];
    ensure!(
        (expected.is_null() && actual.is_null())
            || (expected.is_number() && actual.is_number() && expected.as_f64() == actual.as_f64()),
        "inconsistent tokenizer resource receipt"
    );
    Ok(())
}

pub fn validate_phase_timing(output: &Path, stage_seconds: f64) -> Result<Value> {
    let phases = json_file(&output.join("phase-timing.json"))?;
    ensure!(
        exact_object(
            &phases,
            &["child_session_seconds", "parent_raw_recompute_seconds"]
        ),
        "invalid tokenizer phase timing receipt"
    );
    let child = seconds(&phases["child_session_seconds"])?;
    let parent = seconds(&phases["parent_raw_recompute_seconds"])?;
    ensure!(
        child > 0.0 && parent > 0.0 && child <= SESSION_TIMEOUT && child + parent <= stage_seconds,
        "invalid tokenizer phase timing receipt"
    );
    Ok(phases)
}
