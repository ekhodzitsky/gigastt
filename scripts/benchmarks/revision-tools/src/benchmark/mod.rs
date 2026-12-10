//! Run Criterion on separately compiled revisions, sharing only measurements.
use crate::{
    ROLES, absolute,
    build::{self, BuildRecord},
    immutable_revision,
    worktrees::Worktrees,
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

mod plan;
pub use plan::{BenchmarkPlan, MeasurementPair, MeasurementPaths, PairedMeasurement};

pub const RETAINED_BENCHMARKS: [&str; 7] = [
    "ctc_beam",
    "decode",
    "file_scheduling",
    "mel",
    "raw_telephony",
    "resample",
    "transcript_snapshot",
];

#[derive(Parser)]
pub struct BenchmarkArgs {
    #[arg(long)]
    pub base: String,
    #[arg(long)]
    pub tokenizer_paired_dir: Option<PathBuf>,
    #[arg(long)]
    pub tokenizer_shadow_dir: Option<PathBuf>,
}

pub fn legacy_names() -> BTreeSet<String> {
    RETAINED_BENCHMARKS
        .into_iter()
        .chain(["tokenizer"])
        .map(str::to_owned)
        .collect()
}

pub fn names_from_metadata(metadata: &Value) -> Result<BTreeSet<String>> {
    let packages = metadata["packages"]
        .as_array()
        .context("missing Cargo packages")?;
    let core = packages
        .iter()
        .filter(|package| package["name"] == "gigastt-core")
        .collect::<Vec<_>>();
    ensure!(core.len() == 1, "missing/ambiguous gigastt-core package");
    let mut names = BTreeSet::new();
    for target in core[0]["targets"]
        .as_array()
        .context("missing Cargo targets")?
    {
        let kind = target.get("kind").context("missing Cargo target kind")?;
        if kind == &json!(["bench"]) {
            let name = target["name"]
                .as_str()
                .context("missing Cargo target name")?;
            ensure!(
                names.insert(name.to_owned()),
                "duplicate declared benchmark target"
            );
        }
    }
    Ok(names)
}

fn declared_benchmark_targets(source: &Path) -> Result<BTreeSet<String>> {
    let output = Command::new("cargo")
        .current_dir(source)
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .output()?;
    ensure!(
        output.status.success(),
        "Cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    names_from_metadata(&serde_json::from_slice(&output.stdout)?)
}

pub fn benchmark_build_args(source: &Path, retain_only: bool) -> Result<Vec<String>> {
    build_args_with(source, retain_only, &declared_benchmark_targets)
}

fn build_args_with(
    source: &Path,
    retain_only: bool,
    metadata: &impl Fn(&Path) -> Result<BTreeSet<String>>,
) -> Result<Vec<String>> {
    let mut args = [
        "bench",
        "-p",
        "gigastt-core",
        "--locked",
        "--features",
        "__internals",
        "--no-run",
    ]
    .map(str::to_owned)
    .to_vec();
    if retain_only {
        ensure!(
            metadata(source)? == legacy_names(),
            "declared benchmark target set differs from the paired inventory"
        );
        for name in RETAINED_BENCHMARKS {
            args.extend(["--bench".into(), name.into()]);
        }
    }
    Ok(args)
}

pub fn benchmark_executables(record: &BuildRecord) -> Result<BTreeMap<String, PathBuf>> {
    let mut benches = BTreeMap::new();
    for artifact in &record.executables {
        if artifact.kind == ["bench"] {
            ensure!(
                benches
                    .insert(artifact.target.clone(), artifact.file.path.clone())
                    .is_none(),
                "duplicate benchmark target: {}",
                artifact.target
            );
        }
    }
    Ok(benches)
}

pub fn separate_empty_directories(paths: &[&Path]) -> Result<()> {
    let paths = paths
        .iter()
        .map(|path| absolute(path))
        .collect::<Result<Vec<_>>>()?;
    for (index, path) in paths.iter().enumerate() {
        ensure!(
            !path.exists() || (path.is_dir() && fs::read_dir(path)?.next().is_none()),
            "benchmark comparison requires empty measurement directories"
        );
        for other in &paths[..index] {
            ensure!(
                !path.starts_with(other) && !other.starts_with(path),
                "benchmark measurement directories must be separate"
            );
        }
    }
    Ok(())
}

fn build_benchmarks(
    root: &Path,
    sources: [&Path; 2],
    revisions: [&str; 2],
    paths: &MeasurementPaths,
) -> Result<[BuildRecord; 2]> {
    let retention = paths.retain_only();
    let args = [
        benchmark_build_args(sources[0], retention)?,
        benchmark_build_args(sources[1], retention)?,
    ];
    let mut records = Vec::new();
    for (index, role) in ROLES.into_iter().enumerate() {
        let target = build::target_directory(
            &root.join("target/benchmark-builds"),
            role,
            revisions[index],
        )?;
        let result = build::build(
            sources[index],
            &target,
            &args[index],
            &paths.reports.join(format!("{role}-build.jsonl")),
        )?;
        ensure!(
            result.source_revision == revisions[index],
            "source revision changed during comparison"
        );
        records.push(result);
    }
    records
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing comparison build"))
}

fn compare(
    root: &Path,
    sources: [&Path; 2],
    revisions: [&str; 2],
    paths: &MeasurementPaths,
) -> Result<()> {
    let records = build_benchmarks(root, sources, revisions, paths)?;
    measure_and_verify(&records, sources, paths, &mut |plan| plan.execute(root))
}

fn measure_and_verify(
    records: &[BuildRecord; 2],
    sources: [&Path; 2],
    paths: &MeasurementPaths,
    run: &mut impl FnMut(&BenchmarkPlan) -> Result<()>,
) -> Result<()> {
    write_json(
        &paths.reports.join("build-provenance.json"),
        &BTreeMap::from([("base", &records[0]), ("candidate", &records[1])]),
    )?;
    let plan = BenchmarkPlan::new(records, sources, paths)?;
    crate::cancel::check()?;
    for record in records {
        record.verify_executables()?;
    }
    run(&plan)?;
    crate::cancel::check()?;
    for record in records {
        record.verify_executables()?;
    }
    Ok(())
}

pub fn run(root: &Path, args: BenchmarkArgs) -> Result<()> {
    ensure!(
        args.tokenizer_shadow_dir.is_none() || args.tokenizer_paired_dir.is_some(),
        "tokenizer shadow requires explicit paired measurement"
    );
    let base = immutable_revision(root, &args.base)?;
    let candidate = immutable_revision(root, "HEAD")?;
    let reports = absolute(Path::new(&std::env::var("CRITERION_HOME")?))?;
    let paired = args
        .tokenizer_paired_dir
        .as_deref()
        .map(absolute)
        .transpose()?;
    let shadow = args
        .tokenizer_shadow_dir
        .as_deref()
        .map(absolute)
        .transpose()?;
    let paths = MeasurementPaths {
        reports,
        paired,
        shadow,
    };
    paths.validate()?;
    fs::create_dir_all(&paths.reports)?;
    let worktrees = Worktrees::create(root, [&base, &candidate], "gigastt-benchmark-revisions-")?;
    let result = compare(root, worktrees.sources(), [&base, &candidate], &paths);
    worktrees.complete(result)
}

#[cfg(test)]
mod tests;
