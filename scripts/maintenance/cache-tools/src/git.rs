//! Read only the explicitly selected Git project's bounded worktree registry.
use crate::{
    filesystem::canonical,
    manifest::{absolute, revision},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};
use wait_timeout::ChildExt;

pub type Worktrees = BTreeMap<PathBuf, Option<String>>;
const GIT_OUTPUT: u64 = 1024 * 1024;

fn git_read(repo: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let mut command = Command::new("git");
    command.arg("-C").arg(repo).args(args);
    for (key, _) in std::env::vars_os().filter(|(key, _)| key.to_string_lossy().starts_with("GIT_"))
    {
        command.env_remove(key);
    }
    let mut child = command
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let stdout = child.stdout.take().context("git stdout missing")?;
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let mut output = Vec::new();
        let result = stdout
            .take(GIT_OUTPUT + 1)
            .read_to_end(&mut output)
            .map(|_| output);
        let _ = tx.send(result);
    });
    let Some(status) = child.wait_timeout(Duration::from_secs(10))? else {
        let _ = child.kill();
        let _ = child.wait();
        anyhow::bail!("git inventory timed out");
    };
    ensure!(status.success(), "git inventory failed");
    let output = rx.recv_timeout(Duration::from_secs(1))??;
    ensure!(
        output.len() <= GIT_OUTPUT as usize,
        "git inventory exceeds limit"
    );
    Ok(output)
}

fn parse_worktree(raw: &str, registrations: &mut Worktrees) -> Result<()> {
    let mut fields = BTreeMap::new();
    for field in raw
        .trim_matches('\0')
        .split('\0')
        .filter(|field| !field.is_empty())
    {
        let (key, value) = field.split_once(' ').unwrap_or((field, ""));
        ensure!(
            fields.insert(key, value).is_none(),
            "duplicate worktree field"
        );
    }
    if fields.is_empty() {
        return Ok(());
    }
    let path = absolute(fields.get("worktree").context("missing worktree")?)?;
    let rev = fields.get("HEAD").copied().unwrap_or("");
    let trusted = !["locked", "prunable", "bare"]
        .iter()
        .any(|key| fields.contains_key(key))
        && canonical(&path)
        && revision(rev);
    ensure!(
        !registrations.contains_key(&path),
        "duplicate registered worktree"
    );
    registrations.insert(path, trusted.then(|| rev.to_owned()));
    Ok(())
}

pub fn read_worktrees(repo: &Path) -> Result<Worktrees> {
    let bytes = git_read(repo, &["show", "HEAD:crates/gigastt-core/Cargo.toml"])?;
    let manifest: toml::Value = toml::from_str(std::str::from_utf8(&bytes)?)?;
    let package = manifest
        .get("package")
        .and_then(|package| package.get("name"))
        .and_then(toml::Value::as_str);
    ensure!(package == Some("gigastt-core"), "repository is not gigastt");
    let raw = String::from_utf8(git_read(repo, &["worktree", "list", "--porcelain", "-z"])?)?;
    let records: Vec<_> = raw.split("\0\0").collect();
    ensure!(records.len() <= 1025, "too many registered worktrees");
    let mut registrations = Worktrees::new();
    for record in records {
        parse_worktree(record, &mut registrations)?;
    }
    Ok(registrations)
}
