//! Paired casing/latency measurements with immutable inputs and complete evidence.
mod metrics;
mod quality;
mod reproduce;
pub(crate) mod server;
mod summary;
pub(crate) mod system;
#[cfg(test)]
mod tests;
mod timing;

use crate::{
    LONG_MANIFEST, checked_audio, create_output, digest, measure, prepare::Manifest, read_json,
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub use metrics::{casing, delta};
pub use reproduce::{ReproduceOptions, Reproduction, prepare_reproduction, reproduce};
pub use server::{request, wait_ready};
pub use timing::{Warmup, warmup_pair};

pub const ENCODERS: [(&str, &str); 2] = [
    (
        "rnnt",
        "1d5a6f580b692e38ba35ed98d0f54648808f27b0a147dc11bd8978c15dc1a18f",
    ),
    (
        "e2e_rnnt",
        "16805903b102d8b27bb0253de044f25e33a8a5bf07fce0c4da4ac1a5a7544091",
    ),
];

pub const ARMS: [&str; 2] = ["baseline", "candidate"];
const PORTS: [u16; 2] = [19876, 19877];

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Phase {
    All,
    Quality,
    Timing,
}
impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Quality => "quality",
            Self::Timing => "timing",
        }
    }
}

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub models: PathBuf,
    #[arg(long)]
    pub audio: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    #[arg(long)]
    pub baseline_revision: String,
    #[arg(long)]
    pub candidate_revision: String,
    #[arg(long, default_value_t = 7)]
    pub rounds: usize,
    #[arg(long, value_enum, default_value = "all")]
    pub phase: Phase,
    #[arg(long, default_value = "2,3")]
    pub cpus: String,
}

struct Job {
    options: Options,
    output: PathBuf,
    manifest: Manifest,
}

#[derive(Default)]
struct Evidence {
    quality: Vec<Value>,
    timings: Vec<Value>,
    servers: Vec<Value>,
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    ensure!(
        options.rounds >= 3,
        "at least three timing rounds are required"
    );
    let output = create_output(&options.output)?;
    let affinity = system::affinity(&options.cpus)?;
    let manifest_path = options
        .manifest
        .clone()
        .unwrap_or_else(|| root.join(LONG_MANIFEST));
    let manifest: Manifest = read_json(&manifest_path)?;
    let job = Job {
        options,
        output,
        manifest,
    };
    job.verify()?;
    let metadata = job.metadata(root, &manifest_path, &affinity)?;
    write_json(&job.output.join("metadata.json"), &metadata)?;
    let mut evidence = Evidence::default();
    for (head, _) in ENCODERS {
        let result = job.run_head(head, &mut evidence);
        write_json(&job.output.join("servers.json"), &evidence.servers)?;
        result?;
    }
    let summary = summary::make(&evidence)?;
    write_json(&job.output.join("summary.json"), &summary)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

impl Job {
    fn source(&self, index: usize) -> &Path {
        if index == 0 {
            &self.options.baseline
        } else {
            &self.options.candidate
        }
    }

    fn verify(&self) -> Result<()> {
        for sample in &self.manifest.samples {
            checked_audio(&self.options.audio.join(&sample.file), &sample.sha256)?;
        }
        for (head, checksum) in ENCODERS {
            let path = self
                .options
                .models
                .join(format!("v3_{head}_encoder_int8.onnx"));
            ensure!(
                digest(&path)? == checksum,
                "encoder checksum mismatch: {head}"
            );
        }
        Ok(())
    }

    fn metadata(&self, root: &Path, manifest: &Path, affinity: &[usize]) -> Result<Value> {
        let mut models = serde_json::Map::new();
        for entry in fs::read_dir(&self.options.models)? {
            let path = entry?.path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .context("model filename")?;
            if name.starts_with("v3_") && path.is_file() {
                models.insert(name.to_owned(), json!(digest(&path)?));
            }
        }
        Ok(
            json!({"created_utc":system::created_utc()?,"rustc":command_text("rustc",&["-Vv"])?,
            "baseline_revision":self.options.baseline_revision,"candidate_revision":self.options.candidate_revision,
            "binaries":{"baseline":digest(self.source(0))?,"candidate":digest(self.source(1))?},
            "manifest_sha256":digest(manifest)?,"script_sha256":launcher_hash(root,"benchmark-stitch-case")?,
            "tool_binary_sha256":digest(&std::env::current_exe()?)?,"tool_sources_sha256":sources_hash(root)?,"models":models,"platform":measure::platform()?,
            "cpu":command_text("lscpu",&[])?,"affinity":affinity,"rounds":self.options.rounds,"phase":self.options.phase.as_str(),
            "timing":"Warm sequential REST; alternating AB/BA rounds; one warmup per file and arm; no concurrent requests",
            "startup":"Optimized cache primed before both servers; OS page cache uncontrolled; startup timings descriptive only"}),
        )
    }

    fn run_head(&self, head: &str, evidence: &mut Evidence) -> Result<()> {
        let mut prime = server::start(
            self.source(0),
            19878,
            head,
            (
                &self.options.models,
                &self.output.join(format!("{head}-cache-prime.log")),
            ),
        )?;
        prime.terminate()?;
        prime.finish()?;
        let pair = self.start_pair(head, evidence)?;
        if self.options.phase != Phase::Timing {
            quality::measure(self, head, &pair, evidence)?;
        }
        if self.options.phase != Phase::Quality {
            timing::measure(self, head, &pair, evidence)?;
        }
        stop_pair(pair)
    }

    fn start_pair(&self, head: &str, evidence: &mut Evidence) -> Result<[server::Server; 2]> {
        let mut servers = Vec::new();
        for (index, arm) in ARMS.iter().enumerate() {
            let log = self.output.join(format!("{head}-{arm}.log"));
            let server = server::start(
                self.source(index),
                PORTS[index],
                head,
                (&self.options.models, &log),
            )?;
            server::Server::require_cache(&log)?;
            evidence
                .servers
                .push(json!({"head":head,"arm":arm,"command":server.command,
                "startup_seconds":server.startup_seconds,"model_status":server.model_status()?}));
            servers.push(server);
        }
        servers
            .try_into()
            .map_err(|_| anyhow::anyhow!("server pair missing"))
    }
}

fn stop_pair(mut pair: [server::Server; 2]) -> Result<()> {
    for server in &mut pair {
        server.terminate()?;
    }
    for server in &mut pair {
        server.finish()?;
    }
    Ok(())
}

fn command_text(binary: &str, args: &[&str]) -> Result<String> {
    let result = std::process::Command::new(binary).args(args).output()?;
    ensure!(
        result.status.success(),
        "{binary} failed: {}",
        result.status
    );
    Ok(String::from_utf8(result.stdout)?)
}

fn launcher_hash(root: &Path, name: &str) -> Result<String> {
    digest(&root.join(format!(
        "scripts/benchmarks/quality-tools/src/bin/{name}.rs"
    )))
}

pub fn summarize(quality: Vec<Value>, timings: Vec<Value>) -> Result<Value> {
    summary::make(&Evidence {
        quality,
        timings,
        servers: Vec::new(),
    })
}

pub(crate) fn sources_hash(root: &Path) -> Result<String> {
    let workspace = root.join("scripts");
    let base = workspace.join("benchmarks/quality-tools");
    let mut files = vec![
        workspace.join("Cargo.toml"),
        workspace.join("Cargo.lock"),
        base.join("Cargo.toml"),
    ];
    collect_sources(&base.join("src"), &mut files)?;
    let support = workspace.join("maintenance/tool-support");
    files.push(support.join("Cargo.toml"));
    collect_sources(&support.join("src"), &mut files)?;
    files.sort();
    let mut pins = String::new();
    for file in files {
        let relative = file
            .strip_prefix(&workspace)?
            .to_str()
            .context("tool source path")?;
        #[cfg(windows)]
        let relative = &relative.replace('\\', "/");
        pins.push_str(relative);
        pins.push('\0');
        pins.push_str(&digest(&file)?);
        pins.push('\n');
    }
    Ok(crate::digest_bytes(pins.as_bytes()))
}

fn collect_sources(directory: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            collect_sources(&entry.path(), files)?;
        } else if entry.file_type()?.is_file() {
            files.push(entry.path());
        }
    }
    Ok(())
}
