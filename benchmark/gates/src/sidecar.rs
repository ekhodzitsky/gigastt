//! Decode raw sidecar probe measurements into distributions and throughput.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Debug, PartialEq)]
pub struct Distribution {
    pub n: usize,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub sum_seconds: f64,
}

/// Nearest-rank p95 and median, retaining the original units/sample count.
pub fn distribution(values: &[u64]) -> Distribution {
    if values.is_empty() {
        return Distribution {
            n: 0,
            p50_ms: None,
            p95_ms: None,
            sum_seconds: 0.0,
        };
    }
    let mut ordered = values.to_vec();
    ordered.sort_unstable();
    let n = ordered.len();
    let middle = n / 2;
    let median = if n.is_multiple_of(2) {
        (u128::from(ordered[middle - 1]) + u128::from(ordered[middle])) as f64 / 2.0
    } else {
        ordered[middle] as f64
    };
    let p95 = ordered[(n.saturating_mul(95).div_ceil(100)) - 1];
    let sum: u128 = ordered.iter().map(|&value| u128::from(value)).sum();
    Distribution {
        n,
        p50_ms: Some(median / 1e6),
        p95_ms: Some(p95 as f64 / 1e6),
        sum_seconds: sum as f64 / 1e9,
    }
}

#[derive(Deserialize)]
struct Observation {
    stage: String,
    wait_ns: Option<u64>,
    execution_ns: u64,
}

#[derive(Deserialize)]
struct Row {
    kind: String,
    latency_ns: u64,
    checkout_ns: u64,
    rss_kib: u64,
    first_partial_ns: Option<u64>,
    stop_flush_ns: Option<u64>,
    chunk_ns: Option<Vec<u64>>,
}

#[derive(Deserialize)]
struct Cold {
    latency_ns: u64,
}

/// Required fields from the Linux sidecar probe artifact.
#[derive(Deserialize)]
pub struct Raw {
    case: String,
    pool: u64,
    observations: Vec<Observation>,
    rows: Vec<Row>,
    elapsed_ns: u64,
    process_cpu_ticks: u64,
    audio_seconds: f64,
    after_load_rss_kib: u64,
    load_ns: u64,
    cold_batch: Cold,
    cold_interactive: Cold,
}

#[derive(Serialize)]
pub struct StageSummary {
    wait: Distribution,
    execution: Distribution,
}

#[derive(Serialize)]
pub struct WorkerSummary {
    latency: Distribution,
    checkout: Distribution,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_partial: Option<Distribution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_flush: Option<Distribution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chunk: Option<Distribution>,
}

#[derive(Serialize)]
pub struct Workers {
    interactive: WorkerSummary,
    batch: WorkerSummary,
}

/// Summary schema consumed by the existing published sidecar report.
#[derive(Serialize)]
pub struct Summary {
    case: String,
    pool: u64,
    stages: BTreeMap<String, StageSummary>,
    workers: Workers,
    cpu_seconds: f64,
    elapsed_seconds: f64,
    audio_seconds_per_wall_second: f64,
    requests_per_second: f64,
    peak_sampled_rss_mib: f64,
    after_load_rss_mib: f64,
    load_ms: f64,
    cold_batch_ms: f64,
    cold_interactive_ms: f64,
}

fn stage_summaries(observations: &[Observation]) -> BTreeMap<String, StageSummary> {
    let mut grouped: BTreeMap<&str, Vec<&Observation>> = BTreeMap::new();
    for row in observations {
        grouped.entry(&row.stage).or_default().push(row);
    }
    grouped
        .into_iter()
        .map(|(stage, rows)| {
            let wait: Vec<_> = rows.iter().filter_map(|row| row.wait_ns).collect();
            let execution: Vec<_> = rows.iter().map(|row| row.execution_ns).collect();
            (
                stage.to_owned(),
                StageSummary {
                    wait: distribution(&wait),
                    execution: distribution(&execution),
                },
            )
        })
        .collect()
}

fn worker_summary(raw: &Raw, kind: &str) -> Result<WorkerSummary> {
    let rows: Vec<_> = raw.rows.iter().filter(|row| row.kind == kind).collect();
    let latency: Vec<_> = rows.iter().map(|row| row.latency_ns).collect();
    let checkout: Vec<_> = rows.iter().map(|row| row.checkout_ns).collect();
    let mut summary = WorkerSummary {
        latency: distribution(&latency),
        checkout: distribution(&checkout),
        first_partial: None,
        stop_flush: None,
        chunk: None,
    };
    if kind == "interactive" {
        let first: Vec<_> = rows.iter().filter_map(|row| row.first_partial_ns).collect();
        let mut stop = Vec::new();
        let mut chunks = Vec::new();
        for row in rows {
            stop.push(
                row.stop_flush_ns
                    .context("missing interactive stop_flush_ns")?,
            );
            chunks.extend(
                row.chunk_ns
                    .as_ref()
                    .context("missing interactive chunk_ns")?,
            );
        }
        summary.first_partial = Some(distribution(&first));
        summary.stop_flush = Some(distribution(&stop));
        summary.chunk = Some(distribution(&chunks));
    }
    Ok(summary)
}

/// Preserve opaque wait times, duration units, and separate worker populations.
pub fn summarize(raw: &Raw, tick_rate: u64) -> Result<Summary> {
    ensure!(tick_rate > 0, "CPU tick rate must be positive");
    let elapsed = raw.elapsed_ns as f64 / 1e9;
    ensure!(elapsed > 0.0, "elapsed duration must be positive");
    ensure!(
        raw.audio_seconds.is_finite(),
        "audio duration is not finite"
    );
    let peak = raw
        .rows
        .iter()
        .map(|row| row.rss_kib)
        .max()
        .context("no sampled rows")?;
    let workers = Workers {
        interactive: worker_summary(raw, "interactive")?,
        batch: worker_summary(raw, "batch")?,
    };
    Ok(Summary {
        case: raw.case.clone(),
        pool: raw.pool,
        stages: stage_summaries(&raw.observations),
        workers,
        cpu_seconds: raw.process_cpu_ticks as f64 / tick_rate as f64,
        elapsed_seconds: elapsed,
        audio_seconds_per_wall_second: raw.audio_seconds / elapsed,
        requests_per_second: raw.rows.len() as f64 / elapsed,
        peak_sampled_rss_mib: peak as f64 / 1024.0,
        after_load_rss_mib: raw.after_load_rss_kib as f64 / 1024.0,
        load_ms: raw.load_ns as f64 / 1e6,
        cold_batch_ms: raw.cold_batch.latency_ns as f64 / 1e6,
        cold_interactive_ms: raw.cold_interactive.latency_ns as f64 / 1e6,
    })
}
