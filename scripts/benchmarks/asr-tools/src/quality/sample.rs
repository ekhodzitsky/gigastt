//! Validate per-process configuration, stable evidence and exact pinned warm workload.

use super::{Header, LIMITS};
use crate::{CASES, Config, exactly_keys, field, integer, string};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

pub fn positive(value: &Value) -> Result<f64> {
    let number = value.as_f64().context("invalid positive measurement")?;
    ensure!(
        number.is_finite() && number > 0.0,
        "invalid positive measurement: {value}"
    );
    Ok(number)
}

pub(super) struct SampleChecks<'a> {
    pub config: &'a Config,
    pub header: &'a Header,
    pub reference: &'a Value,
    pub head: &'a str,
}

impl SampleChecks<'_> {
    pub fn check(&self, sample: &Value) -> Result<()> {
        let threads = integer(field(sample, "threads")?)?;
        ensure!(
            sample["provider"] == "cpu"
                && sample["pool_size"].as_u64() == Some(1)
                && matches!(threads, 1 | 2),
            "unexpected ASR execution configuration"
        );
        ensure!(
            sample["cpu_affinity"] == self.header.affinity
                && threads <= self.header.cpus.len() as u64,
            "ASR CPU affinity/threads changed"
        );
        ensure!(
            sample["threads"] == self.reference["threads"]
                && exactly_keys(&sample["cases"], &CASES),
            "incomparable ASR execution configuration"
        );
        let first = string(sample, "first_text")?;
        ensure!(
            !first.trim().is_empty() && sample["first_text"] == self.reference["first_text"],
            "first-call transcript changed"
        );
        for (metric, _) in LIMITS {
            positive(field(sample, metric)?)?;
        }
        ensure!(
            positive(&sample["peak_rss_kib"])? >= positive(&sample["rss_kib"])?,
            "peak RSS below current RSS"
        );
        for name in CASES {
            self.check_case(field(&sample["cases"], name)?, name)?;
        }
        Ok(())
    }

    fn check_case(&self, case: &Value, name: &str) -> Result<()> {
        positive(field(case, "seconds")?)?;
        let duration = positive(field(case, "duration")?)?;
        let workload = field(&self.config.assets["workload"], name)?;
        let iterations = integer(field(case, "iterations")?)?;
        ensure!(
            iterations == integer(field(workload, "iterations")?)?,
            "warm iteration count differs from pinned workload"
        );
        let expected = positive(field(workload, "duration")?)?;
        ensure!(
            (duration - expected).abs() <= 0.001,
            "audio duration differs from pinned workload"
        );
        ensure!(
            !string(case, "text")?.trim().is_empty(),
            "ASR transcript changed: {}/{name}",
            self.head
        );
        let reference = field(&self.reference["cases"], name)?;
        let reference_duration = positive(field(reference, "duration")?)?;
        ensure!(
            (duration - reference_duration).abs() <= 0.001,
            "ASR duration changed"
        );
        Ok(())
    }
}
