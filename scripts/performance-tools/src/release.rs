//! Release authorization requires current exact-main CI and every successful gate.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeSet, process::Command};

pub const REQUIRED_JOBS: [&str; 8] = [
    "Format",
    "Clippy",
    "Unit Tests",
    "Model smoke",
    "Speaker performance",
    "ASR performance",
    "Benchmarks (regression gate)",
    "Quality Gate (WER/RTF/RSS)",
];

fn run_id(run: &Value) -> Result<u64> {
    run["id"].as_u64().context("invalid CI run ID")
}

pub fn run_attempt(run: &Value) -> Result<u64> {
    match run.get("run_attempt") {
        None => Ok(1),
        Some(attempt) => attempt.as_u64().context("invalid CI run attempt"),
    }
}

/// Select the latest main push/manual run, not a previous successful attempt.
pub fn latest_main_run<'a>(runs: &'a [Value], commit: &str) -> Result<&'a Value> {
    let mut latest: Option<(&Value, (u64, u64))> = None;
    for run in runs {
        if run.get("head_sha").context("missing CI head SHA")? == commit
            && matches!(
                run.get("event").context("missing CI event")?.as_str(),
                Some("push" | "workflow_dispatch")
            )
            && run.get("head_branch").context("missing CI branch")? == "main"
        {
            let identity = (run_id(run)?, run_attempt(run)?);
            if latest.is_none_or(|(_, previous)| identity > previous) {
                latest = Some((run, identity));
            }
        }
    }
    latest
        .map(|(run, _)| run)
        .with_context(|| format!("no main CI run for release commit {commit}"))
}

/// Verify success on the latest attempt and require every frozen job context.
pub fn check_release(runs: &[Value], jobs: &[Value], commit: &str) -> Result<u64> {
    let run = latest_main_run(runs, commit)?;
    ensure!(
        run["status"] == "completed" && run["conclusion"] == "success",
        "latest CI for {commit} must complete successfully before release"
    );
    let mut succeeded = BTreeSet::new();
    for job in jobs {
        if job.get("conclusion").context("missing CI job conclusion")? == "success" {
            succeeded.insert(job["name"].as_str().context("missing CI job name")?);
        }
    }
    let required = REQUIRED_JOBS.into_iter().collect::<BTreeSet<_>>();
    let missing = required.difference(&succeeded).copied().collect::<Vec<_>>();
    ensure!(
        missing.is_empty(),
        "required release gates missing or unsuccessful: {}",
        missing.join(", ")
    );
    run_id(run)
}

fn api_pages(endpoint: &str, key: &str) -> Result<Vec<Value>> {
    // gh retains authentication and pagination; unrelated jobs cannot hide gates.
    let result = Command::new("gh")
        .args(["api", "--paginate", "--slurp", endpoint])
        .output()?;
    ensure!(
        result.status.success(),
        "GitHub API failed: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    let pages = serde_json::from_slice::<Value>(&result.stdout)?;
    let mut items = Vec::new();
    for page in pages.as_array().context("invalid GitHub API pages")? {
        items.extend(
            page[key]
                .as_array()
                .context("missing GitHub API entries")?
                .iter()
                .cloned(),
        );
    }
    Ok(items)
}

/// Read exact current CI state without changing any remote state.
pub fn verify_commit(repository: &str, commit: &str) -> Result<u64> {
    ensure!(
        crate::lower_hex(commit, 40),
        "expected full release commit SHA"
    );
    let runs = api_pages(
        &format!("repos/{repository}/actions/workflows/ci.yml/runs?head_sha={commit}&per_page=100"),
        "workflow_runs",
    )?;
    let run = latest_main_run(&runs, commit)?;
    let jobs = api_pages(
        &format!(
            "repos/{repository}/actions/runs/{}/attempts/{}/jobs?per_page=100",
            run_id(run)?,
            run_attempt(run)?
        ),
        "jobs",
    )?;
    check_release(&runs, &jobs, commit)
}
