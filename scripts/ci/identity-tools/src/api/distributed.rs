//! An aggregate proves coverage. Only individual jobs can attest a runner's inputs.
use super::{PHYSICAL_STEPS, conclusion, matching, named, physically_measured};
use crate::{Result, Role, missing, require};
use serde_json::Value;

const SHARDS: [Role; 4] = [Role::Decode, Role::Mel, Role::Resample, Role::Tokenizer];

/// None identifies an older, single-runner benchmark job.
pub(super) fn check(jobs: &[Value], gate: &Value, requested: Role) -> Result<Option<bool>> {
    let steps = gate["steps"].as_array().ok_or_else(missing)?;
    let count = jobs
        .iter()
        .filter_map(|job| job["name"].as_str())
        .filter(|name| name.starts_with("Benchmark comparison ("))
        .count();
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
