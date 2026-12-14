//! Verify exact GitHub workflow/run/job and artifact identities, never mutating GitHub.

use crate::{
    MAX_RECEIPT, ProofError, Result, Role, WORKFLOW,
    commands::{Context, digest, search_timeout},
    missing, require,
};
use serde_json::Value;
use std::{
    io::{Cursor, Read},
    time::Instant,
};
use zip::{ZipReadOptions, read::Config, unstable::read::ZipIterable};

pub const PHYSICAL_STEPS: [(&str, &[&str]); 4] = [
    (
        "Benchmarks (regression gate)",
        &[
            "Compare independently built revisions",
            "Require complete measurements and reject regressions",
        ],
    ),
    (
        "Speaker performance",
        &["Compare actual base and candidate speaker resources and quality"],
    ),
    (
        "ASR performance",
        &[
            "Provision both pinned ASR heads",
            "Compare full ASR revisions",
        ],
    ),
    (
        "Model smoke",
        &["Require performance, bridge and recognition checks"],
    ),
];

pub struct Api<'a> {
    pub context: &'a Context,
    pub repo: &'a str,
    pub deadline: Option<Instant>,
}

impl Api<'_> {
    pub fn get(&self, suffix: &str) -> Result<Value> {
        let bytes = self.context.command(
            &["gh", "api", &format!("repos/{}/{suffix}", self.repo)],
            search_timeout(self.deadline)?,
        )?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn verify_main(&self, base: &str) -> Result<()> {
        require(
            self.get("branches/main")?["commit"]["sha"] == base,
            "accepted main changed",
        )
    }

    pub fn find_run(&self, measured: &str, role: Role) -> Result<(Value, bool)> {
        find_run_with(self.repo, measured, role, |suffix| self.get(suffix))
    }

    pub fn load_receipt(&self, run: &Value, role: Role) -> Result<Value> {
        let id = positive_id(&run["id"])?;
        let attempt = positive_id(&run["run_attempt"])?;
        let inventory = self.get(&format!("actions/runs/{id}/artifacts?per_page=100"))?;
        let artifact = select_artifact(&inventory, role, attempt)?;
        let artifact_id = positive_id(&artifact["id"])?;
        let body = self.context.command(
            &[
                "gh",
                "api",
                &format!("repos/{}/actions/artifacts/{artifact_id}/zip", self.repo),
            ],
            search_timeout(self.deadline)?,
        )?;
        decode_archive(&body, artifact, role)
    }
}

pub(crate) fn positive_id(value: &Value) -> Result<u64> {
    let id = value
        .as_u64()
        .ok_or(ProofError::Unavailable("ValueError"))?;
    require(id > 0, "invalid run identity")?;
    Ok(id)
}

/// Verify that the latest exact workflow attempt is a successful dispatch from the canonical repo.
pub fn check_run(run: &Value, repo: &str, workflow_id: u64, measured: &str) -> Result<()> {
    require(
        run["workflow_id"].as_u64() == Some(workflow_id)
            && run["path"] == WORKFLOW
            && run["repository"]["full_name"] == repo
            && run["head_repository"]["full_name"] == repo
            && run["head_sha"] == measured
            && run["event"] == "workflow_dispatch"
            && run["status"] == "completed"
            && run["conclusion"] == "success"
            && run["run_attempt"]
                .as_u64()
                .is_some_and(|attempt| attempt > 0)
            && run["id"].as_u64().is_some_and(|id| id > 0),
        "physical run identity invalid",
    )
}

fn named<'a>(rows: &'a [Value], name: &str) -> Result<Vec<&'a Value>> {
    let mut found = Vec::new();
    for row in rows {
        if row.get("name").ok_or_else(missing)? == name {
            found.push(row);
        }
    }
    Ok(found)
}

fn matching<'a>(rows: &'a [Value], name: &str, reason: &str) -> Result<&'a Value> {
    let found = named(rows, name)?;
    require(
        found.len() == 1 && found[0]["status"] == "completed",
        reason,
    )?;
    Ok(found[0])
}

fn conclusion<'a>(steps: &'a [Value], required: &str) -> Result<&'a str> {
    matching(steps, required, "physical step unavailable")?["conclusion"]
        .as_str()
        .ok_or_else(missing)
}

fn physically_measured(job: &Value, role_index: usize, required: &[&str]) -> Result<bool> {
    let rows = job["steps"].as_array().ok_or_else(missing)?;
    if role_index == 3 {
        for step in required {
            require(
                conclusion(rows, step)? == "success",
                "model smoke unavailable",
            )?;
        }
        return Ok(true);
    }
    require(
        conclusion(rows, "Check accepted physical performance identity")? == "success",
        "identity check unavailable",
    )?;
    let required = if role_index == 2 {
        require(
            conclusion(rows, required[0])? == "success",
            "ASR model provisioning unavailable",
        )?;
        &required[1..]
    } else {
        required
    };
    let mut enrolled = required.to_vec();
    enrolled.extend([
        "Record physical performance identity",
        "Upload physical performance identity",
    ]);
    let outcomes = enrolled
        .iter()
        .map(|step| conclusion(rows, step))
        .collect::<Result<Vec<_>>>()?;
    let success = outcomes.iter().all(|state| *state == "success");
    require(
        success || outcomes.iter().all(|state| *state == "skipped"),
        "ambiguous physical step history",
    )?;
    Ok(success)
}

fn distributed_benchmarks(jobs: &[Value], gate: &Value) -> Result<bool> {
    let rows = gate["steps"].as_array().ok_or_else(missing)?;
    let verify = "Verify all benchmark shards";
    if named(rows, verify)?.is_empty() {
        return Ok(false);
    }
    for step in ["Require every comparison to succeed", verify] {
        require(
            conclusion(rows, step)? == "success",
            "incomplete benchmark gate",
        )?;
    }
    for shard in ["decode", "mel", "resample", "tokenizer"] {
        let name = format!("Benchmark comparison ({shard})");
        let job = matching(jobs, &name, "missing benchmark shard")?;
        require(job["conclusion"] == "success", "failed benchmark shard")?;
        let steps = job["steps"].as_array().ok_or_else(missing)?;
        for step in PHYSICAL_STEPS[0].1 {
            require(
                conclusion(steps, step)? == "success",
                "missing shard measurement",
            )?;
        }
    }
    Ok(true)
}

/// Check every physical job, even when looking for a single independent role witness.
pub fn check_jobs(jobs: &[Value], role: Role) -> Result<bool> {
    let requested = match role {
        Role::Bench => 0,
        Role::Speaker => 1,
        Role::Asr => 2,
    };
    let mut physical = false;
    for (index, (name, steps)) in PHYSICAL_STEPS.iter().enumerate() {
        let job = matching(jobs, name, "physical job unavailable")?;
        require(job["conclusion"] == "success", "physical job unavailable")?;
        // A distributed comparison has no single reusable CPU identity.
        if index == 0 && distributed_benchmarks(jobs, job)? {
            continue;
        }
        let measured = physically_measured(job, index, steps)?;
        if index == requested {
            physical = measured;
        }
    }
    Ok(physical)
}

fn complete_inventory<'a>(
    value: &'a Value,
    field: &str,
    nonempty: bool,
    message: &str,
) -> Result<&'a [Value]> {
    let rows = value[field].as_array().ok_or_else(missing)?;
    let count = value["total_count"].as_u64().ok_or_else(missing)?;
    require(
        count <= 100 && count == rows.len() as u64 && (!nonempty || count > 0),
        message,
    )?;
    Ok(rows)
}

fn latest_created(rows: &[Value]) -> Result<&Value> {
    let mut candidates = rows
        .iter()
        .map(|row| Ok((row["created_at"].as_str().ok_or_else(missing)?, row)))
        .collect::<Result<Vec<_>>>()?;
    candidates.sort_by_key(|(created, _)| *created);
    let (latest, value) = candidates.pop().ok_or_else(missing)?;
    require(
        !candidates.iter().any(|(created, _)| *created == latest),
        "ambiguous latest physical run",
    )?;
    Ok(value)
}

/// Select precisely the latest physical run, never an earlier successful run after failure.
pub fn find_run_with(
    repo: &str,
    measured: &str,
    role: Role,
    mut get: impl FnMut(&str) -> Result<Value>,
) -> Result<(Value, bool)> {
    let workflow = get("actions/workflows/ci.yml")?;
    require(
        workflow["path"] == WORKFLOW && workflow["state"] == "active",
        "unexpected workflow",
    )?;
    let workflow_id = positive_id(&workflow["id"])?;
    let runs = get(&format!(
        "actions/workflows/{workflow_id}/runs?head_sha={measured}&event=workflow_dispatch&per_page=100"
    ))?;
    let rows = complete_inventory(
        &runs,
        "workflow_runs",
        true,
        "no unambiguous physical run history",
    )?;
    let latest_id = positive_id(&latest_created(rows)?["id"])?;
    let run = get(&format!("actions/runs/{latest_id}"))?;
    require(
        run["id"].as_u64() == Some(latest_id),
        "physical run differs from selected run",
    )?;
    check_run(&run, repo, workflow_id, measured)?;
    let attempt = positive_id(&run["run_attempt"])?;
    let jobs = get(&format!(
        "actions/runs/{latest_id}/attempts/{attempt}/jobs?per_page=100"
    ))?;
    let rows = complete_inventory(&jobs, "jobs", false, "incomplete job inventory")?;
    Ok((run, check_jobs(rows, role)?))
}

pub fn artifact_name(role: Role, attempt: u64) -> String {
    format!("performance-identity-{role}-{attempt}")
}

/// Require a unique nonexpired same-attempt artifact with strict size bounds.
pub fn select_artifact(inventory: &Value, role: Role, attempt: u64) -> Result<&Value> {
    let rows = complete_inventory(
        inventory,
        "artifacts",
        false,
        "incomplete receipt inventory",
    )?;
    let named = named(rows, &artifact_name(role, attempt))?;
    require(
        named.len() == 1
            && named[0]["expired"] == false
            && named[0]["size_in_bytes"]
                .as_u64()
                .is_some_and(|size| size > 0 && size < MAX_RECEIPT as u64),
        "receipt unavailable",
    )?;
    Ok(named[0])
}

/// Verify the API digest and exactly one bounded expected receipt member.
pub fn decode_archive(archive: &[u8], artifact: &Value, role: Role) -> Result<Value> {
    require(
        archive.len() <= MAX_RECEIPT && artifact["digest"] == format!("sha256:{}", digest(archive)),
        "receipt archive integrity or size differs",
    )?;
    let mut zip = ZipIterable::try_new(Cursor::new(archive), Config::default())?
        .enforce_header_consistency(true);
    let entries = zip.files()?;
    require(entries.len() == 1, "unexpected receipt archive contents")?;
    let member = entries.next().ok_or_else(missing)??;
    require(
        member.name()?.as_ref() == format!("{role}.json") && member.size() <= MAX_RECEIPT as u64,
        "unexpected receipt archive contents",
    )?;
    let mut bytes = Vec::new();
    {
        let file = member.with_reader(entries.reader_mut(), ZipReadOptions::default())?;
        file.take(MAX_RECEIPT as u64 + 1).read_to_end(&mut bytes)?;
    }
    require(
        entries.next().is_none(),
        "unexpected receipt archive contents",
    )?;
    require(
        bytes.len() <= MAX_RECEIPT,
        "unexpected receipt archive contents",
    )?;
    Ok(serde_json::from_slice(&bytes)?)
}
