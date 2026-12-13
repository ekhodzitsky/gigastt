//! Offline process execution, private logs and mandatory CPU/cache verification.
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

pub fn binary(path: &Path) -> Result<PathBuf> {
    let candidates: Vec<PathBuf> = if path.is_absolute() || path.components().count() > 1 {
        vec![path.to_owned()]
    } else {
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(path))
            .collect()
    };
    let path = candidates
        .into_iter()
        .find(|path| executable(path))
        .context("gigastt binary not found")?;
    Ok(path.canonicalize()?)
}

fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
}

fn command(binary: &Path) -> Command {
    let mut cmd = Command::new(binary);
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIGASTT_") || key == "RUST_LOG" {
            cmd.env_remove(key);
        }
    }
    cmd
}

fn wait(child: &mut Child, timeout: Duration) -> Result<()> {
    match child.wait_timeout(timeout)? {
        Some(status) => ensure!(status.success(), "gigastt command failed: {status}"),
        None => {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("gigastt command timed out");
        }
    }
    Ok(())
}

pub fn version(binary: &Path) -> Result<String> {
    let mut output = tempfile::tempfile()?;
    let mut child = command(binary)
        .arg("--version")
        .stdout(Stdio::from(output.try_clone()?))
        .spawn()?;
    wait(&mut child, Duration::from_secs(10))?;
    output.seek(SeekFrom::Start(0))?;
    let mut text = String::new();
    output.read_to_string(&mut text)?;
    Ok(text.trim().to_owned())
}

pub struct Engine<'a> {
    pub binary: &'a Path,
    pub models: &'a Path,
    pub variant: &'a str,
    pub threads: u32,
    pub timeout: Duration,
}

fn path_text(path: &Path) -> Result<String> {
    Ok(path
        .to_str()
        .context("diagnostic paths must be UTF-8")?
        .to_owned())
}

fn arguments(engine: &Engine<'_>, audio: &Path, destination: &Path) -> Result<Vec<String>> {
    Ok(vec![
        "--offline".into(),
        "--log-level".into(),
        "info".into(),
        "transcribe".into(),
        path_text(audio)?,
        "--model-dir".into(),
        path_text(engine.models)?,
        "--model-variant".into(),
        engine.variant.into(),
        "--encoder-intra-threads".into(),
        engine.threads.to_string(),
        "--file-window-concurrency".into(),
        "1".into(),
        "--punctuation".into(),
        "off".into(),
        "--itn".into(),
        "off".into(),
        "--format".into(),
        "json".into(),
        "--output".into(),
        path_text(destination)?,
    ])
}

pub fn transcribe(engine: &Engine<'_>, audio: &Path, destination: &Path) -> Result<(Value, Value)> {
    let binary = path_text(engine.binary)?;
    let args = arguments(engine, audio, destination)?;
    let started = Instant::now();
    let log = fs::File::create(destination.with_extension("log"))?;
    let mut child = command(engine.binary)
        .args(&args)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .spawn()?;
    wait(&mut child, engine.timeout)?;
    let response: Value = serde_json::from_reader(fs::File::open(destination)?)?;
    super::alignment::validate_words(&response)?;
    let mut full = vec![binary];
    full.extend(args);
    Ok((
        response,
        json!({"command":full,"wall_seconds":started.elapsed().as_secs_f64()}),
    ))
}

pub fn verify_execution(log: &str, cached: bool) -> Result<()> {
    let cleaner = Regex::new(r"\x1b\[[0-9;]*m")?;
    let log = cleaner.replace_all(log, "");
    ensure!(
        log.contains("execution provider bound execution_provider=\"cpu\"")
            && !log.contains("falling back to CPU execution provider"),
        "CPU execution not confirmed; use a current CPU-only binary and inspect the log"
    );
    let marker = if cached {
        "loaded fresh optimized graph cache"
    } else {
        "loading source model and refreshing optimized graph cache"
    };
    ensure!(
        log.contains(marker),
        "expected graph-cache path not confirmed; inspect the log before comparing"
    );
    Ok(())
}
