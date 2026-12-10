//! Shared bounded subprocess measurement, model fingerprints and metadata.
use anyhow::{Context, Result, bail, ensure};
use nix::{
    sys::signal::{Signal, killpg},
    unistd::Pid,
};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    time::Duration,
};
use wait_timeout::ChildExt;

pub fn command_output(command: &mut Command) -> Result<String> {
    let output = command.output()?;
    ensure!(output.status.success(), "command failed: {}", output.status);
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

pub fn platform() -> Result<String> {
    command_output(Command::new("uname").args(["-s", "-r", "-m"]))
}

pub fn model_names(head: &str) -> [String; 4] {
    [
        format!("v3_{head}_encoder_int8.onnx"),
        format!("v3_{head}_decoder.onnx"),
        format!("v3_{head}_joint.onnx"),
        if head == "rnnt" {
            "v3_vocab.txt".to_owned()
        } else {
            "v3_e2e_rnnt_vocab.txt".to_owned()
        },
    ]
}

pub fn model_fingerprint(pack: &Path, names: &[String; 4]) -> Result<Value> {
    let mut files = serde_json::Map::new();
    for name in names {
        files.insert(name.clone(), json!(crate::digest(&pack.join(name))?));
    }
    Ok(json!({"files": files, "encoder_bytes": fs::metadata(pack.join(&names[0]))?.len()}))
}

pub struct TimedOutput {
    pub wall_seconds: f64,
    pub peak_rss_kib: u64,
}

/// Capture GNU time measurements and both streams; terminate the child group
/// and reap its leader on a hard deadline, including an unsuccessful wait.
pub fn timed(binary: &Path, args: &[String], stem: &Path, timeout: u64) -> Result<TimedOutput> {
    let time = stem.with_extension("time");
    let log = stem.with_extension("log");
    let mut command = Command::new("/usr/bin/time");
    command
        .args(["-f", "%e %M", "-o"])
        .arg(&time)
        .arg(binary)
        .args(args);
    logged(&mut command, &log, timeout)?;
    read_time(&time)
}

pub fn logged(command: &mut Command, log: &Path, timeout: u64) -> Result<()> {
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("GIGASTT_") {
            command.env_remove(key);
        }
    }
    let file = File::create(log)?;
    command
        .env("RUST_LOG", "warn")
        .stdout(Stdio::from(file.try_clone()?))
        .stderr(Stdio::from(file))
        .process_group(0);
    let child = command.spawn()?;
    let mut guard = ChildGuard(Some(child));
    let status = wait_status(&mut guard, Duration::from_secs(timeout))?;
    ensure!(
        status.success(),
        "measurement command failed: {status}; log: {}",
        log.display()
    );
    Ok(())
}

struct ChildGuard(Option<std::process::Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            if let Ok(id) = i32::try_from(child.id()) {
                let _ = killpg(Pid::from_raw(id), Signal::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait_status(guard: &mut ChildGuard, timeout: Duration) -> Result<ExitStatus> {
    let child = guard.0.as_mut().context("missing child")?;
    match child.wait_timeout(timeout)? {
        Some(status) => {
            guard.0 = None;
            Ok(status)
        }
        None => bail!(
            "measurement command timed out after {} seconds",
            timeout.as_secs()
        ),
    }
}

fn read_time(path: &Path) -> Result<TimedOutput> {
    let content = fs::read_to_string(path)?;
    let parts: Vec<_> = content.split_whitespace().collect();
    ensure!(parts.len() == 2, "invalid timing record");
    Ok(TimedOutput {
        wall_seconds: parts[0].parse()?,
        peak_rss_kib: parts[1].parse()?,
    })
}

pub fn path_arg(path: &Path) -> Result<String> {
    Ok(path.to_str().context("non-UTF8 path")?.to_owned())
}

pub fn pack_paths(output: &Path, sample: &str, label: &str) -> PathBuf {
    output.join(format!("pack-{sample}-{label}"))
}
