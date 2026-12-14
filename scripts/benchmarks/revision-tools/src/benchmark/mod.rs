//! Run Criterion on separately compiled revisions, sharing only measurements.
use crate::{
    ROLES, absolute,
    build::{self, BuildRecord},
    immutable_revision,
    worktrees::Worktrees,
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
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
    /// Run one paired CI partition, with both revisions on this machine.
    #[arg(
        long,
        value_enum,
        requires = "tokenizer_paired_dir",
        conflicts_with = "tokenizer_shadow_dir"
    )]
    pub shard: Option<Shard>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Shard {
    Decode,
    Mel,
    Resample,
    Transcript,
    Tokenizer,
}

impl Shard {
    fn targets(self) -> &'static [&'static str] {
        match self {
            Self::Decode => &["decode"],
            Self::Mel => &["mel", "file_scheduling"],
            Self::Resample => &["resample", "raw_telephony"],
            Self::Transcript => &["ctc_beam", "transcript_snapshot"],
            Self::Tokenizer => &[],
        }
    }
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
    let targets = retain_only.then_some(RETAINED_BENCHMARKS.as_slice());
    build_args_with(source, targets, &declared_benchmark_targets)
}

fn build_args_with(
    source: &Path,
    targets: Option<&[&str]>,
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
    if let Some(targets) = targets {
        check_inventory(metadata(source)?)?;
        ensure!(!targets.is_empty(), "empty ordinary benchmark selection");
        for &name in targets {
            args.extend(["--bench".into(), name.into()]);
        }
    }
    Ok(args)
}

fn check_inventory(declared: BTreeSet<String>) -> Result<()> {
    ensure!(
        declared == legacy_names(),
        "declared benchmark target set differs from the paired inventory"
    );
    Ok(())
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

fn benchmark_target(root: &Path, role: &str, revision: &str) -> Result<PathBuf> {
    match crate::runner::reserve(role, revision)? {
        Some(target) => Ok(target),
        None => build::target_directory(&root.join("target/benchmark-builds"), role, revision),
    }
}

fn build_benchmarks(
    root: &Path,
    sources: [&Path; 2],
    revisions: [&str; 2],
    paths: &MeasurementPaths,
) -> Result<[BuildRecord; 2]> {
    let targets = paths.retain_only().then(|| paths.targets());
    let args = [
        build_args_with(sources[0], targets, &declared_benchmark_targets)?,
        build_args_with(sources[1], targets, &declared_benchmark_targets)?,
    ];
    let compile = |index: usize| {
        let role = ROLES[index];
        let target = benchmark_target(root, role, revisions[index])?;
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
        Ok(result)
    };
    if paths.shard.is_some() {
        crate::pair::parallel(compile)
    } else {
        Ok([compile(0)?, compile(1)?])
    }
}

fn tokenizer_plan(
    root: &Path,
    sources: [&Path; 2],
    revisions: [&str; 2],
    output: &Path,
) -> Result<PairedMeasurement> {
    let targets = [
        benchmark_target(root, ROLES[0], revisions[0])?,
        benchmark_target(root, ROLES[1], revisions[1])?,
    ];
    for target in &targets {
        fs::create_dir_all(target)?;
    }
    Ok(PairedMeasurement {
        revisions: revisions.map(str::to_owned),
        sources: sources.map(Path::to_owned),
        targets,
        output: output.to_owned(),
    })
}

fn compare(
    root: &Path,
    sources: [&Path; 2],
    revisions: [&str; 2],
    paths: &MeasurementPaths,
) -> Result<()> {
    if paths.shard == Some(Shard::Tokenizer) {
        for source in sources {
            check_inventory(declared_benchmark_targets(source)?)?;
        }
        let output = paths.paired.as_deref().context("missing paired output")?;
        let paired = tokenizer_plan(root, sources, revisions, output)?;
        return paired.run(root);
    }
    let records = build_benchmarks(root, sources, revisions, paths)?;
    measure_and_verify(&records, sources, paths, &mut |plan| plan.execute(root))
}

fn measure_and_verify(
    records: &[BuildRecord; 2],
    sources: [&Path; 2],
    paths: &MeasurementPaths,
    run: &mut impl FnMut(&BenchmarkPlan) -> Result<Vec<String>>,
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
    let completed = run(&plan)?;
    crate::cancel::check()?;
    for record in records {
        record.verify_executables()?;
    }
    if paths.shard == Some(Shard::Transcript) {
        ensure!(
            completed == paths.targets(),
            "incomplete transcript probe pairs"
        );
        write_json(
            &paths.reports.join("transcript-runs.json"),
            &BTreeMap::from(ROLES.map(|side| (side, &completed))),
        )?;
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
        shard: args.shard,
    };
    paths.prepare()?;
    let worktrees = Worktrees::create(root, [&base, &candidate], "gigastt-benchmark-revisions-")?;
    let result = compare(root, worktrees.sources(), [&base, &candidate], &paths);
    worktrees.complete(result)
}

#[cfg(test)]
mod tests;
