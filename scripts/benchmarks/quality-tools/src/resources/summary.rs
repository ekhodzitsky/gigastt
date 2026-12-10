//! Aggregate the four balanced rounds exactly as archived resource evidence.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub fn summarize(rounds: &[Value]) -> Result<Value> {
    validate_rounds(rounds)?;
    let mut summary = json!({});
    for label in ["baseline", "candidate"] {
        let selected: Vec<_> = rounds
            .iter()
            .filter(|round| round["label"] == label)
            .collect();
        ensure!(selected.len() == 2, "incomplete ABBA rounds");
        let rows = selected
            .iter()
            .map(|round| round["rows"].as_array().context("round rows"))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let audio = sum(&rows, "duration_s")?;
        ensure!(audio > 0.0, "empty resource measurements");
        let mut wall = rows
            .iter()
            .map(|row| number(row, "wall_s"))
            .collect::<Result<Vec<_>>>()?;
        wall.sort_by(f64::total_cmp);
        let m = wall.len() / 2;
        let median = if wall.len().is_multiple_of(2) {
            (wall[m - 1] + wall[m]) / 2.0
        } else {
            wall[m]
        };
        summary[label] = json!({"n":rows.len(),"audio_s":audio,
            "aggregate_request_rtf":sum(&rows,"wall_s")?/audio,
            "aggregate_cpu_rtf":sum(&rows,"server_cpu_s")?/audio,
            "median_request_s":median,
            "max_sampled_pss_kib":maximum(&selected,"smaps_rollup_Pss_kib")?,
            "max_sampled_rss_kib":maximum(&selected,"smaps_rollup_Rss_kib")?});
    }
    Ok(summary)
}

fn maximum(rows: &[&Value], key: &str) -> Result<u64> {
    rows.iter()
        .map(|row| {
            row["sampled_peak_resources"][key]
                .as_u64()
                .context("missing sampled peak")
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .context("missing sampled peak")
}

fn number(row: &Value, key: &str) -> Result<f64> {
    let value = row[key]
        .as_f64()
        .with_context(|| format!("missing {key}"))?;
    ensure!(value.is_finite(), "invalid {key}");
    Ok(value)
}

fn sum(rows: &[&Value], key: &str) -> Result<f64> {
    rows.iter().map(|row| number(row, key)).sum()
}

fn validate_rounds(rounds: &[Value]) -> Result<()> {
    ensure!(rounds.len() == 4, "incomplete ABBA rounds");
    for (index, label) in ["baseline", "candidate", "candidate", "baseline"]
        .into_iter()
        .enumerate()
    {
        ensure!(
            rounds[index]["label"] == label
                && rounds[index]["round"].as_u64() == Some(index as u64),
            "ABBA round order mismatch"
        );
    }
    Ok(())
}
