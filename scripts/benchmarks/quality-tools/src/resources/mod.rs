//! Balanced single-job resource comparison; no recognition quality claim.
mod measure;
mod proc;
mod samples;
mod summary;

pub use proc::{fields, peaks};
pub use samples::{Input, samples};
pub use summary::summarize;

use crate::{digest, write_json};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const ORDER: [&str; 4] = ["baseline", "candidate", "candidate", "baseline"];

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    pub binary: PathBuf,
    #[arg(long)]
    pub baseline_model_dir: PathBuf,
    #[arg(long)]
    pub candidate_model_dir: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub cache: PathBuf,
    #[arg(long)]
    pub dry_run: bool,
}

impl Options {
    fn model_dir(&self, label: &str) -> &Path {
        if label == "baseline" {
            &self.baseline_model_dir
        } else {
            &self.candidate_model_dir
        }
    }
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    let rows = samples(root)?;
    let mut identity = identity(&options, &rows)?;
    identity["measurement_script_sha256"] = json!(digest(&root.join(
        "scripts/benchmarks/quality-tools/src/bin/measure-small-quantization-resources.rs"
    ))?);
    identity["tool_binary_sha256"] = json!(digest(&std::env::current_exe()?)?);
    identity["tool_sources_sha256"] = json!(crate::stitch::sources_hash(root)?);
    if options.dry_run {
        println!("{}", serde_json::to_string_pretty(&identity)?);
        return Ok(());
    }
    ensure!(
        cfg!(target_os = "linux"),
        "resource measurement requires Linux /proc"
    );
    fs::create_dir_all(&options.cache)?;
    if let Some(parent) = options.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    ensure!(
        !options.output.exists(),
        "Refusing to overwrite existing resource result"
    );
    let mut report = json!({"identity":identity,"completed":false,"rounds":[]});
    atomic_write(&options.output, &report)?;
    for (index, label) in ORDER.iter().enumerate() {
        let round = measure::round(&options, label, index, &rows)?;
        report["rounds"]
            .as_array_mut()
            .context("rounds")?
            .push(round);
        atomic_write(&options.output, &report)?;
    }
    report["summary"] = summarize(report["rounds"].as_array().context("rounds")?)?;
    report["completed"] = json!(true);
    atomic_write(&options.output, &report)
}

pub fn identity(options: &Options, rows: &[Input]) -> Result<Value> {
    let mut models = serde_json::Map::new();
    for label in ["baseline", "candidate"] {
        models.insert(label.to_owned(), model_pins(options.model_dir(label))?);
    }
    let samples: Vec<_> = rows.iter().map(|row| row.identity.clone()).collect();
    Ok(
        json!({"binary_sha256":digest(&options.binary)?,"platform":crate::measure::platform()?,"cpu_count":cpu_count()?,
        "models":models,"selection":"First manifest recording per language, all three conditions; 15 inputs fixed before timing",
        "order":ORDER,"scope":"Sequential one-job REST wall latency; CPU pool=2, encoder threads=3; no quality claim",
        "startup_policy":"Fresh optimized cache per launch, OS page cache uncontrolled; startup is not disk-cold boot",
        "memory_policy":"Linux process RSS/PSS sampled every 200ms; VmHWM includes startup; sampled peaks are lower bounds",
        "contention_policy":"Run after quality workers stop; unrelated host load may remain, ABBA reduces linear drift but is not isolation",
        "samples":samples}),
    )
}

#[cfg(target_os = "linux")]
fn cpu_count() -> Result<Option<i64>> {
    Ok(nix::unistd::sysconf(
        nix::unistd::SysconfVar::_NPROCESSORS_ONLN,
    )?)
}
#[cfg(not(target_os = "linux"))]
fn cpu_count() -> Result<Option<i64>> {
    Ok(std::thread::available_parallelism()
        .ok()
        .map(|n| n.get() as i64))
}

fn model_pins(directory: &Path) -> Result<Value> {
    let mut pins = serde_json::Map::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_file()
            && matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("onnx" | "json" | "txt" | "toml")
            )
        {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .context("model name")?;
            pins.insert(
                name.to_owned(),
                json!({"sha256":digest(&path)?,"bytes":fs::metadata(&path)?.len()}),
            );
        }
    }
    Ok(Value::Object(pins))
}

fn atomic_write(path: &Path, report: &Value) -> Result<()> {
    let temporary = path.with_extension("tmp");
    write_json(&temporary, report)?;
    fs::rename(temporary, path)?;
    Ok(())
}
