//! Validate commit ancestry, proposed refs, and publication event metadata.

use crate::{Failure, Result, Scanner, git};
use serde_json::Value;
use std::{collections::BTreeSet, io::BufRead, path::Path};

pub fn commit_range(spec: &str) -> Result<Vec<String>> {
    Ok(git::text(&["rev-list", "--end-of-options", spec])?
        .lines()
        .map(str::to_owned)
        .collect())
}

pub fn check_commits(scanner: &Scanner, revisions: Vec<String>) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    for revision in revisions {
        let message = git::text(&["show", "-s", "--format=%B", &revision])?;
        errors.extend(scanner.scan_text("commit message", &message)?);
        let paths = changed_paths(&revision)?;
        for path in paths {
            let data = git::output(&["show", &format!("{revision}:{path}")])?;
            errors.extend(scanner.check_file(&path, &data)?);
        }
    }
    Ok(errors)
}

fn changed_paths(revision: &str) -> Result<BTreeSet<String>> {
    let raw = git::output(&[
        "diff-tree",
        "--root",
        "--no-commit-id",
        "--name-only",
        "-r",
        "--diff-filter=ACMT",
        "--no-renames",
        "-m",
        "-z",
        revision,
    ])?;
    raw.split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(|path| Ok(std::str::from_utf8(path)?.to_owned()))
        .collect()
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .ok_or(Failure::Key)?
        .as_str()
        .ok_or(Failure::Invalid)
}

fn optional_text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(""),
        Some(field) => field.as_str().ok_or(Failure::Invalid),
    }
}

fn oid_valid(oid: &str) -> bool {
    matches!(oid.len(), 40 | 64) && oid.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn is_zero(oid: &str) -> bool {
    !oid.is_empty() && oid.bytes().all(|byte| byte == b'0')
}

fn resolve_commit(oid: &str) -> Result<String> {
    if !oid_valid(oid) {
        return Err(Failure::Invalid);
    }
    let resolved = git::text(&[
        "rev-parse",
        "--verify",
        "--end-of-options",
        &format!("{oid}^{{commit}}"),
    ])?;
    Ok(resolved.trim().into())
}

/// Review GitHub event data without treating any field as shell code.
pub fn check_event(
    scanner: &Scanner,
    path: &Path,
    reviewed: Option<&ReviewIdentity>,
) -> Result<Vec<String>> {
    let event: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    if !event.is_object() {
        return Err(Failure::Invalid);
    }
    if let Some(pr) = event.get("pull_request") {
        if let Some(identity) = reviewed {
            identity.check(pr)?;
        }
        return check_pr(scanner, pr);
    }
    if reviewed.is_some() {
        return Err(Failure::ReviewedPr);
    }
    let before = optional_text(&event, "before")?;
    let after = optional_text(&event, "after")?;
    if before.is_empty() || after.is_empty() {
        return Ok(Vec::new());
    }
    let mut errors = scanner.scan_text("pushed ref", optional_text(&event, "ref")?)?;
    errors.extend(check_commits(
        scanner,
        push_event_revisions(before, after)?,
    )?);
    Ok(errors)
}

/// The exact source revision and repository whose PR is being reviewed.
pub struct ReviewIdentity {
    sha: String,
    repo: String,
}

impl ReviewIdentity {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            sha: std::env::var("GITHUB_SHA").map_err(|_| Failure::Key)?,
            repo: std::env::var("GITHUB_REPOSITORY").map_err(|_| Failure::Key)?,
        })
    }

    fn check(&self, pr: &Value) -> Result<()> {
        let head = pr.get("head").ok_or(Failure::Key)?;
        let base = pr.get("base").ok_or(Failure::Key)?;
        let repo = base.get("repo").ok_or(Failure::Key)?;
        if field(head, "sha")? != self.sha || field(repo, "full_name")? != self.repo {
            return Err(Failure::ReviewedPr);
        }
        Ok(())
    }
}

fn check_pr(scanner: &Scanner, pr: &Value) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    for key in ["title", "body"] {
        errors.extend(scanner.scan_text(&format!("pull request {key}"), optional_text(pr, key)?)?);
    }
    let head = pr.get("head").ok_or(Failure::Key)?;
    let base = pr.get("base").ok_or(Failure::Key)?;
    errors.extend(scanner.scan_text("pull request branch", field(head, "ref")?)?);
    let base = resolve_commit(field(base, "sha")?)?;
    let head = resolve_commit(field(head, "sha")?)?;
    errors.extend(check_commits(
        scanner,
        commit_range(&format!("{base}..{head}"))?,
    )?);
    Ok(errors)
}

fn push_event_revisions(before: &str, after: &str) -> Result<Vec<String>> {
    if !oid_valid(before) || !oid_valid(after) {
        return Err(Failure::Invalid);
    }
    if is_zero(after) {
        return Ok(Vec::new());
    }
    let after = resolve_commit(after)?;
    let mut spec = after.clone();
    if !is_zero(before) {
        // A checkout after history rewriting can lack the old tip. Review
        // all new ancestry without fetching the removed history.
        match resolve_commit(before) {
            Ok(base) => spec = format!("{base}..{after}"),
            Err(Failure::Git) => {}
            Err(error) => return Err(error),
        }
    }
    commit_range(&spec)
}

struct RefUpdate<'a> {
    local_ref: &'a str,
    local_oid: &'a str,
    remote_ref: &'a str,
    remote_oid: &'a str,
}

impl<'a> RefUpdate<'a> {
    fn parse(line: &'a str) -> Result<Self> {
        let fields: Vec<_> = line.split_whitespace().collect();
        let [local_ref, local_oid, remote_ref, remote_oid] = fields[..] else {
            return Err(Failure::Invalid);
        };
        if !oid_valid(local_oid) || !oid_valid(remote_oid) {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            local_ref,
            local_oid,
            remote_ref,
            remote_oid,
        })
    }

    fn revisions(&self) -> Result<Vec<String>> {
        if is_zero(self.remote_oid) {
            return Ok(
                git::text(&["rev-list", self.local_oid, "--not", "--remotes"])?
                    .lines()
                    .map(str::to_owned)
                    .collect(),
            );
        }
        commit_range(&format!("{}..{}", self.remote_oid, self.local_oid))
    }

    fn check(&self, scanner: &Scanner) -> Result<Vec<String>> {
        let mut errors = git::check_tree(scanner, self.local_oid)?;
        errors.extend(scanner.scan_text("local ref", self.local_ref)?);
        errors.extend(scanner.scan_text("remote ref", self.remote_ref)?);
        if git::text(&["cat-file", "-t", self.local_oid])?.trim() == "tag" {
            errors.extend(scanner.scan_text(
                "tag annotation",
                &git::text(&["cat-file", "tag", self.local_oid])?,
            )?);
        }
        Ok(errors)
    }
}

/// Inspect the exact proposed objects and all newly published commit history.
pub fn check_push(scanner: &Scanner, input: impl BufRead) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    let mut revisions = BTreeSet::new();
    for line in input.lines() {
        let line = line?;
        let change = RefUpdate::parse(&line)?;
        if is_zero(change.local_oid) {
            continue;
        }
        errors.extend(change.check(scanner)?);
        revisions.extend(change.revisions()?);
    }
    errors.extend(check_commits(scanner, revisions.into_iter().collect())?);
    Ok(errors)
}
