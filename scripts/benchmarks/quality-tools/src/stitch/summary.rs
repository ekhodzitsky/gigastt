//! Deterministic paired statistics from all retained rows.
use super::{ARMS, ENCODERS, Evidence};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(super) fn make(evidence: &Evidence) -> Result<Value> {
    let mut summary = json!({"quality":{},"timing":{}});
    for (head, _) in ENCODERS {
        let rows: Vec<_> = evidence
            .quality
            .iter()
            .filter(|row| row["head"] == head)
            .collect();
        summary["quality"][head] = quality_summary(&rows)?;
        if !evidence.timings.is_empty() {
            for sample in ["long_example", "podlodka-306"] {
                let rows: Vec<_> = evidence
                    .timings
                    .iter()
                    .filter(|row| row["head"] == head && row["sample"] == sample)
                    .collect();
                summary["timing"][format!("{head}/{sample}")] = timing_summary(&rows)?;
            }
        }
    }
    Ok(summary)
}

fn quality_summary(rows: &[&Value]) -> Result<Value> {
    let mut summary = json!({"cases":rows.len(),"audio_seconds":sum_f64(rows,"audio_seconds")?,
        "reference_words":sum_u64(rows,"reference_words")?,
        "changed_words":rows.iter().map(|row|row["changes"].as_array().map(Vec::len).unwrap_or_default()).sum::<usize>()});
    for arm in ARMS {
        let mut sdi = [0u64; 3];
        let mut errors = 0u64;
        for row in rows {
            let counts: [u64; 3] = serde_json::from_value(row[arm]["normalized_sdi"].clone())?;
            for i in 0..3 {
                sdi[i] += counts[i];
            }
            errors += row[arm]["casing"]["initial_case_errors"]
                .as_u64()
                .unwrap_or_default();
        }
        summary[arm] = json!({"normalized_sdi":sdi,"case_errors_on_aligned_podcast_words":errors});
    }
    Ok(summary)
}

fn timing_summary(rows: &[&Value]) -> Result<Value> {
    let baseline: Vec<_> = rows
        .iter()
        .copied()
        .filter(|row| row["arm"] == "baseline")
        .collect();
    let candidate: Vec<_> = rows
        .iter()
        .copied()
        .filter(|row| row["arm"] == "candidate")
        .collect();
    ensure!(
        baseline.len() == candidate.len() && !baseline.is_empty(),
        "incomplete paired timings"
    );
    let mut ratios = Vec::new();
    for (a, b) in baseline.iter().zip(&candidate) {
        ensure!(a["round"] == b["round"], "timing rounds mismatch");
        let base = number(a, "seconds")?;
        ensure!(base > 0.0, "invalid baseline timing");
        ratios.push(number(b, "seconds")? / base);
    }
    let mut result = json!({"median_paired_ratio":median(ratios)?});
    for (arm, rows) in [("baseline", baseline), ("candidate", candidate)] {
        for key in ["seconds", "rtf", "cpu_seconds", "VmRSS", "VmHWM"] {
            let values = rows
                .iter()
                .map(|row| number(row, key))
                .collect::<Result<Vec<_>>>()?;
            result[arm][key] = json!(median(values)?);
        }
    }
    Ok(result)
}

fn median(mut values: Vec<f64>) -> Result<f64> {
    ensure!(
        !values.is_empty() && values.iter().all(|n| n.is_finite()),
        "invalid median"
    );
    values.sort_by(f64::total_cmp);
    let m = values.len() / 2;
    Ok(if values.len().is_multiple_of(2) {
        (values[m - 1] + values[m]) / 2.0
    } else {
        values[m]
    })
}

fn number(row: &Value, key: &str) -> Result<f64> {
    row[key].as_f64().with_context(|| format!("invalid {key}"))
}
fn sum_f64(rows: &[&Value], key: &str) -> Result<f64> {
    rows.iter().map(|row| number(row, key)).sum()
}
fn sum_u64(rows: &[&Value], key: &str) -> Result<u64> {
    rows.iter()
        .map(|row| row[key].as_u64().with_context(|| format!("invalid {key}")))
        .sum()
}
