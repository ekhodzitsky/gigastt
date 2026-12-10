//! Cargo message artifact identities from an exact source and separate target.
use crate::{absolute, digest, git, git_bytes, is_commit, sha};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIdentity {
    pub path: PathBuf,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Executable {
    #[serde(flatten)]
    pub file: FileIdentity,
    pub target: String,
    pub kind: Vec<String>,
    pub test: bool,
    pub fresh: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildRecord {
    pub source_revision: String,
    pub source_tree: String,
    pub tracked_diff_sha256: String,
    pub target_dir: PathBuf,
    pub executables: Vec<Executable>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub injected_harness_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_binary_sha256: Option<String>,
}

pub fn target_directory(root: &Path, label: &str, revision: &str) -> Result<PathBuf> {
    ensure!(
        matches!(label, "base" | "candidate") && is_commit(revision),
        "expected comparison side and full commit SHA"
    );
    let parent = absolute(root)?.join(label);
    let target = parent.join(revision);
    ensure!(
        !parent.is_symlink() && !target.is_symlink() && absolute(&target)? == target,
        "comparison target escapes its revision directory"
    );
    Ok(target)
}

pub fn executable_record(binary: &Path, target: &Path) -> Result<FileIdentity> {
    let binary = binary.canonicalize()?;
    let target = absolute(target)?;
    ensure!(
        binary.starts_with(&target),
        "Cargo executable outside revision target: {} (expected {})",
        binary.display(),
        target.display()
    );
    Ok(FileIdentity {
        sha256: sha(&binary)?,
        path: binary,
    })
}

impl BuildRecord {
    pub fn verify_executables(&self) -> Result<()> {
        for artifact in &self.executables {
            ensure!(
                executable_record(&artifact.file.path, &self.target_dir)? == artifact.file,
                "benchmark executable changed after provenance capture"
            );
        }
        Ok(())
    }
}

fn artifact(entry: &Value, target: &Path) -> Result<Option<Executable>> {
    if entry["reason"] != "compiler-artifact" || entry["executable"].is_null() {
        return Ok(None);
    }
    let binary = PathBuf::from(
        entry["executable"]
            .as_str()
            .context("invalid Cargo executable")?,
    );
    ensure!(!binary.as_os_str().is_empty(), "empty Cargo executable");
    let file = executable_record(&binary, target)?;
    let name = entry["target"]["name"]
        .as_str()
        .context("missing Cargo target name")?
        .to_owned();
    let kind = serde_json::from_value::<Vec<String>>(entry["target"]["kind"].clone())?;
    let test = match entry["profile"].get("test") {
        Some(value) => value.as_bool().context("invalid Cargo test marker")?,
        None => false,
    };
    let fresh = entry["fresh"]
        .as_bool()
        .context("invalid Cargo fresh marker")?;
    Ok(Some(Executable {
        file,
        target: name,
        kind,
        test,
        fresh,
    }))
}

fn parse_artifacts(stdout: &[u8]) -> Result<Vec<Value>> {
    let stdout = std::str::from_utf8(stdout)?;
    stdout
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("invalid Cargo artifact stream")
}

fn build_command(source: &Path, target: &Path, args: &[String]) -> Command {
    let mut command = Command::new("cargo");
    command
        .current_dir(source)
        .args(args)
        .arg("--manifest-path")
        .arg(source.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(target)
        .arg("--message-format=json");
    command
}

fn show_compiler_messages(artifacts: &[Value]) -> Result<()> {
    let mut stdout = io::stdout().lock();
    for entry in artifacts
        .iter()
        .filter(|entry| entry["reason"] == "compiler-message")
    {
        writeln!(
            stdout,
            "{}",
            entry["message"]["rendered"].as_str().unwrap_or("")
        )?;
        stdout.flush()?;
    }
    Ok(())
}

fn collect_executables(artifacts: &[Value], target: &Path) -> Result<Vec<Executable>> {
    let mut executables = Vec::new();
    for entry in artifacts {
        if let Some(artifact) = artifact(entry, target)? {
            executables.push(artifact);
        }
    }
    ensure!(
        !executables.is_empty(),
        "Cargo produced no executable artifacts"
    );
    Ok(executables)
}

fn source_snapshot(source: &Path, target: &Path) -> Result<BuildRecord> {
    Ok(BuildRecord {
        source_revision: git(source, &["rev-parse", "HEAD"])?,
        source_tree: git(source, &["rev-parse", "HEAD^{tree}"])?,
        tracked_diff_sha256: digest(&git_bytes(source, &["diff", "--binary", "HEAD"])?),
        target_dir: target.to_path_buf(),
        executables: Vec::new(),
        injected_harness_sha256: None,
        measured_binary_sha256: None,
    })
}

pub fn build(
    source: &Path,
    target: &Path,
    cargo_args: &[String],
    log: &Path,
) -> Result<BuildRecord> {
    crate::cancel::check()?;
    let source = source.canonicalize()?;
    let target = absolute(target)?;
    let mut record = source_snapshot(&source, &target)?;
    let output = build_command(&source, &target, cargo_args)
        .stderr(std::process::Stdio::inherit())
        .output()?;
    fs::write(log, &output.stdout)?;
    crate::cancel::check()?;
    let artifacts = parse_artifacts(&output.stdout)?;
    if !output.status.success() {
        show_compiler_messages(&artifacts)?;
    }
    ensure!(
        output.status.success(),
        "Cargo comparison build failed: {}",
        output.status
    );
    record.executables = collect_executables(&artifacts, &target)?;
    ensure!(
        record.source_revision == git(&source, &["rev-parse", "HEAD"])?
            && record.source_tree == git(&source, &["rev-parse", "HEAD^{tree}"])?
            && record.tracked_diff_sha256
                == digest(&git_bytes(&source, &["diff", "--binary", "HEAD"])?),
        "source revision or tracked diff changed during comparison build"
    );
    Ok(record)
}
