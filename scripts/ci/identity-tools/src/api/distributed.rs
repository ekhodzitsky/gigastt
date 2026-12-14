//! An aggregate proves coverage. Only individual jobs can attest a runner's inputs.
use super::{PHYSICAL_STEPS, conclusion, matching, named, physically_measured};
use crate::{Result, Role, missing, require};
use serde_json::Value;

const SHARDS: [Role; 5] = [
    Role::Decode,
    Role::Mel,
    Role::Resample,
    Role::Transcript,
    Role::Tokenizer,
];

fn worker_count(jobs: &[Value], prefix: &str) -> usize {
    jobs.iter()
        .filter_map(|job| job["name"].as_str())
        .filter(|name| name.starts_with(prefix))
        .count()
}

/// None identifies an older, single-runner benchmark job.
pub(super) fn check(jobs: &[Value], gate: &Value, requested: Role) -> Result<Option<bool>> {
    let steps = gate["steps"].as_array().ok_or_else(missing)?;
    let count = worker_count(jobs, "Benchmark comparison (");
    let verify = "Verify all benchmark shards";
    if named(steps, verify)?.is_empty() {
        require(count == 0, "missing benchmark aggregate")?;
        return Ok(None);
    }
    require(count == SHARDS.len(), "unexpected benchmark matrix")?;
    for step in ["Require every comparison to succeed", verify] {
        require(
            conclusion(steps, step)? == "success",
            "incomplete benchmark gate",
        )?;
    }
    let mut enrolled = None;
    let mut measured = false;
    for shard in SHARDS {
        let name = format!("Benchmark comparison ({shard})");
        let job = matching(jobs, &name, "missing benchmark shard")?;
        require(job["conclusion"] == "success", "failed benchmark shard")?;
        let physical = shard_history(job)?;
        let current = physical.is_some();
        require(
            *enrolled.get_or_insert(current) == current,
            "mixed benchmark histories",
        )?;
        if shard == requested {
            measured = physical == Some(true);
        }
    }
    Ok(Some(measured))
}

// Historical distributed runs predate per-shard receipts. They can support
// independent ASR/speaker evidence, but can never be a physical shard anchor.
fn shard_history(job: &Value) -> Result<Option<bool>> {
    let steps = job["steps"].as_array().ok_or_else(missing)?;
    if named(steps, "Check accepted physical performance identity")?.is_empty() {
        for step in [
            "Record physical performance identity",
            "Upload physical performance identity",
        ] {
            require(
                named(steps, step)?.is_empty(),
                "missing shard identity check",
            )?;
        }
        for step in PHYSICAL_STEPS[0].1 {
            require(
                conclusion(steps, step)? == "success",
                "missing shard measurement",
            )?;
        }
        return Ok(None);
    }
    require(
        conclusion(steps, "Retain verified benchmark shard")? == "success",
        "unverified benchmark shard",
    )?;
    physically_measured(job, 0, PHYSICAL_STEPS[0].1).map(Some)
}

/// A split run must prove both heads, including when a different role is requested.
/// Only the requested worker can provide its own physical measurement.
pub(super) fn asr(jobs: &[Value], gate: &Value, requested: Role) -> Result<Option<bool>> {
    let steps = gate["steps"].as_array().ok_or_else(missing)?;
    let count = worker_count(jobs, "ASR comparison (");
    let require_both = "Require both heads to succeed";
    let verify = "Verify both ASR heads";
    if count == 0 && named(steps, require_both)?.is_empty() && named(steps, verify)?.is_empty() {
        return Ok(None);
    }
    require(count == 2, "unexpected ASR matrix")?;
    for step in [require_both, verify] {
        require(conclusion(steps, step)? == "success", "incomplete ASR gate")?;
    }
    for step in PHYSICAL_STEPS[2].1.iter().copied().chain([
        "Check accepted physical performance identity",
        "Record physical performance identity",
        "Upload physical performance identity",
    ]) {
        require(named(steps, step)?.is_empty(), "mixed ASR histories")?;
    }
    let mut measured = false;
    for role in [Role::Rnnt, Role::E2eRnnt] {
        let physical = asr_worker(jobs, role)?;
        if role == requested {
            measured = physical;
        }
    }
    Ok(Some(measured))
}

fn asr_worker(jobs: &[Value], role: Role) -> Result<bool> {
    let head = role.asr_head().ok_or_else(missing)?;
    let name = format!("ASR comparison ({head})");
    let job = matching(jobs, &name, "missing ASR head")?;
    require(job["conclusion"] == "success", "failed ASR head")?;
    let rows = job["steps"].as_array().ok_or_else(missing)?;
    for step in [
        "Bind ASR evidence to this attempt",
        "Retain verified ASR head",
    ] {
        require(conclusion(rows, step)? == "success", "unverified ASR head")?;
    }
    physically_measured(job, 2, PHYSICAL_STEPS[2].1)
}
