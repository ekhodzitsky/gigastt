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

#[derive(Debug, Clone)]
pub struct MeasurementPair {
    pub first: PathBuf,
    pub second: PathBuf,
    pub first_source: PathBuf,
    pub second_source: PathBuf,
    pub reports: PathBuf,
    pub short_tokenizer: bool,
}

impl MeasurementPair {
    fn run(&self) -> Result<()> {
        let selections = if self.short_tokenizer {
            vec!["--exact", "tokenizer_decode/decode_64_ids"]
        } else {
            vec![]
        };
        for (binary, source, operation) in [
            (&self.first, &self.first_source, "--save-baseline"),
            (&self.second, &self.second_source, "--baseline"),
        ] {
            crate::cancel::check()?;
            checked(
                Command::new(binary)
                    .current_dir(source)
                    .env("CRITERION_HOME", &self.reports)
                    .args(["--bench", "--noplot", operation, "main"])
                    .args(&selections),
            )?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct PairedMeasurement {
    pub revisions: [String; 2],
    pub sources: [PathBuf; 2],
    pub targets: [PathBuf; 2],
    pub output: PathBuf,
}

impl PairedMeasurement {
    pub(super) fn warmup_command(&self, index: usize) -> Command {
        let source = &self.sources[index];
        let mut command = Command::new("cargo");
        command
            .current_dir(source)
            .args(["build", "--profile", "bench", "--locked", "--manifest-path"])
            .arg(source.join("crates/gigastt-core/Cargo.toml"))
            .args([
                "--features",
                "__internals",
                "--bench",
                "ctc_beam",
                "--target-dir",
            ])
            .arg(&self.targets[index]);
        command
    }

    // Building a bench also resolves dev dependencies used by the wrapper example.
    // A library-only warmup leaves that work to the two serial guarded builds.
    pub(super) fn warmup(&self) -> Result<()> {
        crate::pair::parallel(|index| checked(&mut self.warmup_command(index)))?;
        Ok(())
    }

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

fn simple_pair(binaries: [PathBuf; 2], sources: [&Path; 2], reports: &Path) -> MeasurementPair {
    let [first, second] = binaries;
    MeasurementPair {
        first,
        second,
        first_source: sources[0].into(),
        second_source: sources[1].into(),
        reports: reports.into(),
        short_tokenizer: false,
    }
}

fn legacy_pairs(
    binaries: [PathBuf; 2],
    sources: [&Path; 2],
    reports: &Path,
) -> Vec<MeasurementPair> {
    let primary = simple_pair(binaries.clone(), sources, reports);
    let mut reverse = simple_pair(
        [binaries[1].clone(), binaries[0].clone()],
        [sources[1], sources[0]],
        &reports.join("order-check/reverse"),
    );
    reverse.short_tokenizer = true;
    let mut control = simple_pair(
        [binaries[0].clone(), binaries[0].clone()],
        [sources[0], sources[0]],
        &reports.join("order-check/control"),
    );
    control.short_tokenizer = true;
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
            ordinary.push(simple_pair([first, second], sources, &paths.reports));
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

    pub fn execute(&self, root: &Path) -> Result<()> {
        self.execute_with(&mut MeasurementPair::run, &mut |measurement| {
            measurement.run(root)
        })
    }

    pub(super) fn execute_with(
        &self,
        pair: &mut impl FnMut(&MeasurementPair) -> Result<()>,
        paired: &mut impl FnMut(&PairedMeasurement) -> Result<()>,
    ) -> Result<()> {
        for measurement in &self.ordinary {
            pair(measurement)?;
        }
        if let Some(measurement) = &self.paired {
            paired(measurement)?;
        }
        Ok(())
    }
}
