//! Native probe setup and exact child invocation receipts.
use crate::MODEL;
use anyhow::{Context, Result, ensure};
use gigastt_revision_tools::sha;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

mod build;
mod capture;
mod model;
pub use build::{BuildMode, BuildSpec, Probe, build_env, build_probe};
pub use model::download_model;

#[cfg(unix)]
pub fn model_link(package: &Path, temp: &Path, arm: &str) -> Result<PathBuf> {
    let parent = temp.join(format!("{arm}-model"));
    fs::create_dir(&parent)?;
    let model = parent.join(MODEL);
    std::os::unix::fs::symlink(package, &model)?;
    Ok(model)
}

#[cfg(not(unix))]
pub fn model_link(_: &Path, _: &Path, _: &str) -> Result<PathBuf> {
    anyhow::bail!("Core ML model links require Unix")
}

pub fn peak_rss(stderr: &str) -> Result<u64> {
    let mut values = Vec::new();
    for line in stderr.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() == 5 && fields[1..] == ["maximum", "resident", "set", "size"] {
            values.push(fields[0].parse::<u64>().context("invalid peak RSS")?);
        }
    }
    ensure!(values.len() == 1, "missing peak RSS from macOS time");
    Ok(values[0])
}

pub fn record(log: &str, prefix: &str) -> Result<Value> {
    let mut records = Vec::new();
    let marker = format!("{prefix}{{");
    for line in log.lines().filter(|line| line.contains(&marker)) {
        let (_, json) = line
            .split_once(prefix)
            .context("missing probe record marker")?;
        records.push(serde_json::from_str::<Value>(json)?);
    }
    ensure!(records.len() == 1, "missing or duplicate probe record");
    records.pop().context("missing probe record")
}

pub struct Measurement<'a> {
    pub root: &'a Path,
    pub probe: &'a Probe,
    pub model: &'a Path,
    pub log: &'a Path,
    pub phase: Option<&'a str>,
}

impl Measurement<'_> {
    pub fn run(&self) -> Result<Value> {
        self.probe.verify()?;
        let mut command = if self.phase.is_some() {
            Command::new(&self.probe.binary)
        } else {
            let mut cmd = Command::new("/usr/bin/time");
            cmd.arg("-l").arg(&self.probe.binary);
            cmd
        };
        command
            .current_dir(self.root)
            .env("LC_ALL", "C")
            .env("GIGASTT_OBJC_PROBE_MODEL", self.model)
            .args([
                self.probe.test,
                "--ignored",
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ]);
        if let Some(phase) = self.phase {
            command.env("GIGASTT_OBJC_PILOT_PHASE", phase);
        }
        let result = capture::run(&mut command, Duration::from_secs(300))?;
        let log = format!("{}{}", result.stdout, result.stderr);
        fs::write(self.log, &log)?;
        result.check()?;
        self.probe.verify()?;
        if self.phase.is_some() {
            record(&log, "objc cached load ")
        } else {
            let mut row = record(&log, "objc revision ")?;
            row["peak_rss_bytes"] = serde_json::json!(peak_rss(&result.stderr)?);
            Ok(row)
        }
    }
}

pub fn verify_sha(path: &Path, expected: &str) -> Result<()> {
    ensure!(sha(path)? == expected, "probe executable changed");
    Ok(())
}
