//! Locked native tests in temporary worktrees with exact binary/build receipts.
use crate::{native::verify_sha, run_text};
use anyhow::{Context, Result, ensure};
use filetime::{FileTime, set_file_times};
use gigastt_revision_tools::{absolute, build::executable_record, digest, git, git_bytes, sha};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

const BRIDGE: &str = "crates/gigastt-core/src/runtime/coreml/bridge.rs";
const MANIFEST: &str = "crates/gigastt-core/Cargo.toml";
const LIB_SOURCE: &str = "crates/gigastt-core/src/lib.rs";
const GATE_TEST: &str = "runtime::coreml::bridge::revision_probe::test_objc_revision_probe";
const PILOT_TEST: &str = "runtime::coreml::bridge::cached_load_pilot::test_cached_load_pilot";

#[derive(Clone, Copy)]
pub enum BuildMode<'a> {
    Gate { flags: &'a str },
    Pilot { flags: &'a str },
}

impl BuildMode<'_> {
    fn test(self) -> &'static str {
        match self {
            Self::Gate { .. } => GATE_TEST,
            Self::Pilot { .. } => PILOT_TEST,
        }
    }

    fn overlay(self) -> (&'static str, &'static str) {
        match self {
            Self::Gate { .. } => (
                "objc_revision_probe.rs",
                "\n#[cfg(test)]\n#[path = \"objc_revision_probe.rs\"]\nmod revision_probe;\n",
            ),
            Self::Pilot { .. } => (
                "objc_cached_load_pilot.rs",
                "\n#[cfg(test)]\n#[path = \"objc_cached_load_pilot.rs\"]\nmod cached_load_pilot;\n",
            ),
        }
    }
}

pub struct BuildSpec<'a> {
    pub root: &'a Path,
    pub tree: &'a Path,
    pub temp: &'a Path,
    pub output: &'a Path,
    pub arm: &'a str,
    pub revision: &'a str,
    pub harness: &'a [u8],
    pub mode: BuildMode<'a>,
}

pub struct Probe {
    pub binary: PathBuf,
    pub sha256: String,
    pub test: &'static str,
    pub provenance: Value,
}

impl Probe {
    pub fn verify(&self) -> Result<()> {
        verify_sha(&self.binary, &self.sha256)
    }
}

pub struct BuildEnv {
    pub archive: PathBuf,
    pub flags: String,
}

pub fn encoded_flags(encoded: Option<&str>, rustflags: &str, archive: &Path) -> Result<String> {
    let mut flags: Vec<String> = match encoded {
        Some("") => Vec::new(),
        Some(value) => value.split('\x1f').map(str::to_owned).collect(),
        None => rustflags.split_whitespace().map(str::to_owned).collect(),
    };
    let archive = archive.to_str().context("non-UTF8 compiler runtime path")?;
    ensure!(
        !archive.contains(['\n', '\r', '\x1f']),
        "invalid compiler runtime path"
    );
    flags.extend(["-C".to_owned(), format!("link-arg={archive}")]);
    Ok(flags.join("\x1f"))
}

pub fn build_env(root: &Path) -> Result<BuildEnv> {
    let resource = run_text(
        root,
        &["xcrun", "--sdk", "macosx", "clang", "--print-resource-dir"],
    )?;
    let resource = resource.trim();
    ensure!(
        !resource.is_empty() && !resource.contains(['\n', '\r', '\x1f']),
        "invalid clang resource directory"
    );
    let archive = PathBuf::from(resource).join("lib/darwin/libclang_rt.osx.a");
    ensure!(
        archive.is_file(),
        "missing compiler runtime: {}",
        archive.display()
    );
    let encoded = std::env::var_os("CARGO_ENCODED_RUSTFLAGS")
        .map(|value| {
            value
                .into_string()
                .map_err(|_| anyhow::anyhow!("invalid encoded Rust flags"))
        })
        .transpose()?;
    let rustflags = if encoded.is_none() {
        std::env::var("RUSTFLAGS").unwrap_or_default()
    } else {
        String::new()
    };
    let flags = encoded_flags(encoded.as_deref(), &rustflags, &archive)?;
    Ok(BuildEnv { archive, flags })
}

fn inject(spec: &BuildSpec<'_>) -> Result<()> {
    let bridge = spec.tree.join(BRIDGE);
    ensure!(
        bridge.is_file() && !bridge.is_symlink(),
        "missing expected bridge source"
    );
    let (name, append) = spec.mode.overlay();
    let module = bridge.with_file_name(name);
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(module)?
        .write_all(spec.harness)?;
    OpenOptions::new()
        .append(true)
        .open(bridge)?
        .write_all(append.as_bytes())?;
    Ok(())
}

fn source_receipt(spec: &BuildSpec<'_>) -> Result<Value> {
    let revision = git(spec.tree, &["rev-parse", "HEAD"])?;
    ensure!(revision == spec.revision, "build source revision changed");
    Ok(
        json!({"source_revision":revision,"source_tree":git(spec.tree,&["rev-parse","HEAD^{tree}"])?,
        "cargo_lock_sha256":sha(&spec.tree.join("Cargo.lock"))?,
        "tracked_diff_sha256":digest(&git_bytes(spec.tree,&["diff","--binary","HEAD"])?) }),
    )
}

fn build_command(spec: &BuildSpec<'_>) -> Command {
    let mut command = Command::new("cargo");
    let (cwd, flags) = match spec.mode {
        BuildMode::Gate { flags } => (spec.root, flags),
        BuildMode::Pilot { flags } => (spec.tree, flags),
    };
    command
        .current_dir(cwd)
        .env("CARGO_ENCODED_RUSTFLAGS", flags)
        .args(["test", "--manifest-path"])
        .arg(spec.tree.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(spec.root.join("target"))
        .args([
            "-p",
            "gigastt-core",
            "--features",
            "ane",
            "--release",
            "--locked",
            "--lib",
            "--no-run",
            "--message-format=json",
        ]);
    command
}

fn artifact_stream(bytes: &[u8]) -> Result<Vec<Value>> {
    std::str::from_utf8(bytes)?
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("invalid Cargo artifact log")
}

fn check_artifact(spec: &BuildSpec<'_>, rows: &[Value]) -> Result<Value> {
    let tests = rows
        .iter()
        .filter(|row| {
            row["reason"] == "compiler-artifact"
                && row["executable"].is_string()
                && row["profile"]["test"] == true
        })
        .collect::<Vec<_>>();
    ensure!(tests.len() == 1, "expected one release test executable");
    let artifact = tests[0];
    let fresh = artifact["fresh"]
        .as_bool()
        .context("missing Cargo freshness marker")?;
    if matches!(spec.mode, BuildMode::Pilot { .. }) {
        ensure!(!fresh, "pilot executable must be built from this worktree");
    }
    let path = |field: &Value| -> Result<PathBuf> {
        absolute(Path::new(
            field.as_str().context("missing Cargo source path")?,
        ))
    };
    ensure!(
        path(&artifact["manifest_path"])? == spec.tree.join(MANIFEST).canonicalize()?,
        "unexpected Cargo manifest"
    );
    ensure!(
        path(&artifact["target"]["src_path"])? == spec.tree.join(LIB_SOURCE).canonicalize()?,
        "unexpected Cargo test source"
    );
    Ok(artifact.clone())
}

fn build_artifact(spec: &BuildSpec<'_>) -> Result<Value> {
    let result = build_command(spec).output()?;
    fs::write(
        spec.output.join(format!("{}-build.jsonl", spec.arm)),
        &result.stdout,
    )?;
    fs::write(
        spec.output.join(format!("{}-build.stderr", spec.arm)),
        &result.stderr,
    )?;
    let rows = artifact_stream(&result.stdout)?;
    if !result.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        for row in &rows {
            if row["reason"] == "compiler-message" {
                eprintln!("{}", row["message"]["rendered"].as_str().unwrap_or(""));
            }
        }
    }
    ensure!(
        result.status.success(),
        "Core ML probe build failed: {}",
        result.status
    );
    check_artifact(spec, &rows)
}

fn copy_probe(spec: &BuildSpec<'_>, artifact: &Value, mut receipt: Value) -> Result<Probe> {
    let executable = Path::new(
        artifact["executable"]
            .as_str()
            .context("missing probe executable")?,
    );
    let file = executable_record(executable, &spec.root.join("target"))?;
    let binary = spec.temp.join(format!("{}-probe", spec.arm));
    ensure!(
        !binary.exists() && !binary.is_symlink(),
        "probe copy collision"
    );
    let metadata = fs::metadata(&file.path)?;
    fs::copy(&file.path, &binary)?;
    set_file_times(
        &binary,
        FileTime::from_last_access_time(&metadata),
        FileTime::from_last_modification_time(&metadata),
    )?;
    verify_sha(&binary, &file.sha256)?;
    list_probe(spec, &binary, &file.sha256)?;
    receipt["executable"] = json!(file.path);
    receipt["executable_sha256"] = json!(file.sha256);
    receipt["cargo_fresh"] = artifact["fresh"].clone();
    receipt["copied_executable_sha256"] = json!(file.sha256);
    Ok(Probe {
        binary,
        sha256: file.sha256,
        test: spec.mode.test(),
        provenance: receipt,
    })
}

fn list_probe(spec: &BuildSpec<'_>, binary: &Path, sha: &str) -> Result<()> {
    let listing = Command::new(binary)
        .current_dir(spec.root)
        .args([spec.mode.test(), "--ignored", "--exact", "--list"])
        .output()?;
    ensure!(listing.status.success(), "Core ML probe listing failed");
    let text = String::from_utf8(listing.stdout)?;
    ensure!(
        text.lines()
            .any(|line| line == format!("{}: test", spec.mode.test())),
        "probe missing"
    );
    verify_sha(binary, sha)?;
    Ok(())
}

pub fn build_probe(spec: &BuildSpec<'_>) -> Result<Probe> {
    inject(spec)?;
    let receipt = source_receipt(spec)?;
    let artifact = build_artifact(spec)?;
    ensure!(
        source_receipt(spec)? == receipt,
        "build source identity changed"
    );
    let (name, _) = spec.mode.overlay();
    ensure!(
        sha(&spec.tree.join(BRIDGE).with_file_name(name))? == digest(spec.harness),
        "injected harness changed"
    );
    copy_probe(spec, &artifact, receipt)
}

#[cfg(test)]
mod tests;
