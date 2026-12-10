//! Resolve exact, distinct ancestors for manual CI comparisons.
use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::process::Command;

/// A baseline must be a distinct ancestor in the local repository.
pub fn resolve(revision: &str, repository: &Path) -> Result<String> {
    ensure!(
        crate::is_commit(revision),
        "baseline_sha must be a full lowercase commit SHA"
    );
    let git = |args: &[&str]| -> Result<String> {
        let output = Command::new("git")
            .args(args)
            .current_dir(repository)
            .output()?;
        ensure!(
            output.status.success(),
            "baseline must be an available ancestor of the candidate"
        );
        Ok(String::from_utf8(output.stdout)?.trim().to_owned())
    };
    let commit = git(&[
        "rev-parse",
        "--verify",
        "--end-of-options",
        &format!("{revision}^{{commit}}"),
    ])?;
    ensure!(
        commit == revision && commit != git(&["rev-parse", "HEAD"])?,
        "baseline must be a distinct commit, not the candidate"
    );
    git(&["merge-base", "--is-ancestor", &commit, "HEAD"])
        .context("baseline must be an available ancestor of the candidate")?;
    Ok(commit)
}
