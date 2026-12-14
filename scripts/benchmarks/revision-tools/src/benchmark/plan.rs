//! Explicit ordinary, shadow and paired measurement order without fallback.
use super::{RETAINED_BENCHMARKS, Shard, benchmark_executables, separate_empty_directories};
use crate::{build::BuildRecord, checked};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Command,
};

pub struct MeasurementPaths {
    pub reports: PathBuf,
    pub paired: Option<PathBuf>,
    pub shadow: Option<PathBuf>,
    pub shard: Option<Shard>,
}

impl MeasurementPaths {
    pub(super) fn targets(&self) -> &'static [&'static str] {
        self.shard.map_or(&RETAINED_BENCHMARKS, Shard::targets)
    }

    pub fn retain_only(&self) -> bool {
        self.paired.is_some() && self.shadow.is_none()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.shard.is_none() || self.retain_only(),
            "shards require paired output without shadow measurements"
        );
        ensure!(
            self.shadow.is_none() || self.paired.is_some(),
            "tokenizer shadow requires explicit paired measurement"
        );
        let paths = std::iter::once(self.reports.as_path())
            .chain(self.paired.as_deref())
            .chain(self.shadow.as_deref())
            .collect::<Vec<_>>();
        separate_empty_directories(&paths)
    }

    pub(super) fn prepare(&self) -> Result<()> {
        self.validate()?;
        std::fs::create_dir_all(&self.reports)?;
        if self.shard.is_some() {
            std::fs::create_dir_all(self.paired.as_ref().context("missing paired output")?)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    Whole,
    ShortTokenizer,
    ByCase,
}

#[derive(Debug, Clone)]
pub struct MeasurementPair {
    target: String,
    pub first: PathBuf,
    pub second: PathBuf,
    pub first_source: PathBuf,
    pub second_source: PathBuf,
    pub reports: PathBuf,
    pub(super) scope: Scope,
}

impl MeasurementPair {
    fn run(&self) -> Result<()> {
        match self.scope {
            Scope::Whole => self.run_pair(&[], None),
            Scope::ShortTokenizer => {
                self.run_pair(&["--exact", "tokenizer_decode/decode_64_ids"], None)
            }
            Scope::ByCase => self.run_cases(),
        }
    }

    // Avoid a full suite's worth of drift between the two G.722 observations.
    // The gate independently requires the complete reviewed case inventory.
    pub(super) fn run_cases(&self) -> Result<()> {
        let cases = list_cases(&self.first, &self.first_source)?;
        ensure!(
            cases == list_cases(&self.second, &self.second_source)?,
            "decode case inventories differ"
        );
        let cpu = decode_cpu()?;
        for case in cases {
            self.run_pair(&["--exact", &case], cpu)?;
        }
        Ok(())
    }

    fn run_pair(&self, selections: &[&str], cpu: Option<usize>) -> Result<()> {
        for (binary, source, operation) in [
            (&self.first, &self.first_source, "--save-baseline"),
            (&self.second, &self.second_source, "--baseline"),
        ] {
            crate::cancel::check()?;
            let mut command = if let Some(cpu) = cpu {
                let mut pinned = Command::new("taskset");
                pinned.args(["--cpu-list", &cpu.to_string()]).arg(binary);
                pinned
            } else {
                Command::new(binary)
            };
            checked(
                command
                    .current_dir(source)
                    .env("CRITERION_HOME", &self.reports)
                    .args(["--bench", "--noplot", operation, "main"])
                    .args(selections),
            )?;
        }
        Ok(())
    }
}

// Constrain only the two measured child processes, never compiler parallelism.
#[cfg(target_os = "linux")]
fn decode_cpu() -> Result<Option<usize>> {
    use nix::{
        sched::{CpuSet, sched_getaffinity},
        unistd::Pid,
    };
    let allowed = sched_getaffinity(Pid::from_raw(0))?;
    for cpu in (0..CpuSet::count()).rev() {
        if allowed.is_set(cpu)? {
            eprintln!("Decode comparison CPU: {cpu}");
            return Ok(Some(cpu));
        }
    }
    anyhow::bail!("no allowed CPU for decode comparisons")
}

#[cfg(not(target_os = "linux"))]
fn decode_cpu() -> Result<Option<usize>> {
    Ok(None)
}

fn list_cases(binary: &Path, source: &Path) -> Result<Vec<String>> {
    crate::cancel::check()?;
    let output = Command::new(binary)
        .current_dir(source)
        .args(["--bench", "--list", "--format", "terse"])
        .output()?;
    ensure!(
        output.status.success(),
        "Criterion listing failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut cases = Vec::new();
    for line in std::str::from_utf8(&output.stdout)?.lines() {
        let name = line
            .strip_suffix(": benchmark")
            .context("invalid Criterion listing")?;
        ensure!(
            !name.is_empty() && !name.starts_with('-') && !cases.iter().any(|entry| entry == name),
            "empty, duplicate or invalid Criterion case: {name}"
        );
        cases.push(name.to_owned());
    }
    ensure!(!cases.is_empty(), "empty Criterion listing");
    Ok(cases)
}

#[derive(Debug)]
pub struct PairedMeasurement {
    pub revisions: [String; 2],
    pub sources: [PathBuf; 2],
    pub targets: [PathBuf; 2],
    pub output: PathBuf,
}

impl PairedMeasurement {
    pub(super) fn run(&self, root: &Path) -> Result<()> {
        crate::cancel::check()?;
        let tool = root.join("scripts/benchmarks/tokenizer-tools");
        let binary = root.join("scripts/target/release/tokenizer-comparison");
        checked(
            Command::new("cargo")
                .current_dir(root)
                .args(["build", "--release", "--locked", "--manifest-path"])
                .arg(tool.join("Cargo.toml"))
                .args(["--bin", "tokenizer-comparison"]),
        )?;
        crate::cancel::check()?;
        checked(
            Command::new(binary)
                .current_dir(root)
                .arg("measure")
                .args(&self.revisions)
                .arg(&self.output)
                .arg("--base-source")
                .arg(&self.sources[0])
                .arg("--candidate-source")
                .arg(&self.sources[1])
                .arg("--base-target")
                .arg(&self.targets[0])
                .arg("--candidate-target")
                .arg(&self.targets[1]),
        )
    }
}

pub struct BenchmarkPlan {
    pub ordinary: Vec<MeasurementPair>,
    pub paired: Option<PairedMeasurement>,
}

fn simple_pair(
    target: &str,
    binaries: [PathBuf; 2],
    sources: [&Path; 2],
    reports: &Path,
) -> MeasurementPair {
    let [first, second] = binaries;
    MeasurementPair {
        target: target.into(),
        first,
        second,
        first_source: sources[0].into(),
        second_source: sources[1].into(),
        reports: reports.into(),
        scope: Scope::Whole,
    }
}

fn legacy_pairs(
    binaries: [PathBuf; 2],
    sources: [&Path; 2],
    reports: &Path,
) -> Vec<MeasurementPair> {
    let primary = simple_pair("tokenizer", binaries.clone(), sources, reports);
    let mut reverse = simple_pair(
        "tokenizer",
        [binaries[1].clone(), binaries[0].clone()],
        [sources[1], sources[0]],
        &reports.join("order-check/reverse"),
    );
    reverse.scope = Scope::ShortTokenizer;
    let mut control = simple_pair(
        "tokenizer",
        [binaries[0].clone(), binaries[0].clone()],
        [sources[0], sources[0]],
        &reports.join("order-check/control"),
    );
    control.scope = Scope::ShortTokenizer;
    vec![primary, reverse, control]
}

fn legacy_or_retained(
    base: &mut BTreeMap<String, PathBuf>,
    candidate: &mut BTreeMap<String, PathBuf>,
    sources: [&Path; 2],
    paths: &MeasurementPaths,
) -> Result<Vec<MeasurementPair>> {
    let mut ordinary = Vec::new();
    if paths.retain_only() {
        let required = paths.targets().iter().copied().collect::<BTreeSet<_>>();
        ensure!(
            !required.is_empty() && base.keys().map(String::as_str).eq(required),
            "built benchmark target set differs from the paired inventory"
        );
    } else {
        let tokenizer = base
            .remove("tokenizer")
            .context("missing tokenizer benchmark executable")?;
        let other = candidate
            .remove("tokenizer")
            .context("missing tokenizer benchmark executable")?;
        let reports = if paths.paired.is_some() {
            paths.shadow.as_deref().context("missing shadow reports")?
        } else {
            &paths.reports
        };
        ordinary.extend(legacy_pairs([tokenizer, other], sources, reports));
    }
    Ok(ordinary)
}

impl BenchmarkPlan {
    pub fn new(
        records: &[BuildRecord; 2],
        sources: [&Path; 2],
        paths: &MeasurementPaths,
    ) -> Result<Self> {
        let mut base = benchmark_executables(&records[0])?;
        let mut candidate = benchmark_executables(&records[1])?;
        ensure!(
            base.keys().eq(candidate.keys()),
            "benchmark target sets differ between revisions"
        );
        let mut ordinary = legacy_or_retained(&mut base, &mut candidate, sources, paths)?;
        for (name, first) in base {
            let second = candidate
                .remove(&name)
                .context("missing comparable benchmark target")?;
            let mut pair = simple_pair(&name, [first, second], sources, &paths.reports);
            if paths.shard == Some(Shard::Decode) && name == "decode" {
                pair.scope = Scope::ByCase;
            }
            ordinary.push(pair);
        }
        let paired = paths
            .paired
            .as_ref()
            .filter(|_| paths.shard.is_none())
            .map(|output| PairedMeasurement {
                revisions: records
                    .each_ref()
                    .map(|record| record.source_revision.clone()),
                sources: sources.map(Path::to_path_buf),
                targets: records.each_ref().map(|record| record.target_dir.clone()),
                output: output.clone(),
            });
        Ok(Self { ordinary, paired })
    }

    pub fn execute(&self, root: &Path) -> Result<Vec<String>> {
        self.execute_with(&mut MeasurementPair::run, &mut |measurement| {
            measurement.run(root)
        })
    }

    pub(super) fn execute_with(
        &self,
        pair: &mut impl FnMut(&MeasurementPair) -> Result<()>,
        paired: &mut impl FnMut(&PairedMeasurement) -> Result<()>,
    ) -> Result<Vec<String>> {
        let mut completed = Vec::with_capacity(self.ordinary.len());
        for measurement in &self.ordinary {
            pair(measurement)?;
            completed.push(measurement.target.clone());
        }
        if let Some(measurement) = &self.paired {
            paired(measurement)?;
        }
        Ok(completed)
    }
}
