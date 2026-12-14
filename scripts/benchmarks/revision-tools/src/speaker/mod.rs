//! Compare immutable independent speaker production-path probes.
use crate::{
    ROLES, absolute,
    build::{self, BuildRecord, executable_record},
    checked, digest, immutable_revision, sha,
    worktrees::Worktrees,
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

mod capture;
mod checks;
mod overlay;
use capture::{Invocation, capture};
use overlay::inject;

pub const TEST: &str = "inference::diarization::revision_probe::test_speaker_revision_probe";

#[derive(Parser)]
pub struct SpeakerArgs {
    #[arg(long)]
    pub base: String,
    #[arg(long, default_value = "HEAD")]
    pub candidate: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub candidate_model_checks: bool,
}

#[derive(Debug)]
pub(super) struct Probe {
    pub path: PathBuf,
    pub sha256: String,
}

impl Probe {
    fn verify(&self) -> Result<()> {
        ensure!(
            sha(&self.path)? == self.sha256,
            "speaker executable differs from build receipt"
        );
        Ok(())
    }
}

struct Role<'a> {
    name: &'a str,
    source: &'a Path,
    revision: &'a str,
    target: PathBuf,
    log: PathBuf,
    copy: PathBuf,
}

fn build_probe(role: &Role<'_>, harness: &[u8]) -> Result<BuildRecord> {
    let args = [
        "test",
        "-p",
        "gigastt-core",
        "--release",
        "--locked",
        "--test",
        "speaker_revision",
        "--no-run",
    ]
    .map(str::to_owned);
    let mut provenance = build::build(role.source, &role.target, &args, &role.log)?;
    ensure!(
        provenance.source_revision == role.revision,
        "source revision changed during comparison"
    );
    let driver = role
        .source
        .join("crates/gigastt-core/tests/speaker_revision.rs");
    ensure!(fs::read(driver)? == harness, "speaker driver changed");
    provenance.injected_harness_sha256 = Some(digest(harness));
    Ok(provenance)
}

fn copy_probe(role: &Role<'_>, record: &mut BuildRecord) -> Result<Probe> {
    let tests = record
        .executables
        .iter()
        .filter(|artifact| artifact.test)
        .collect::<Vec<_>>();
    ensure!(
        tests.len() == 1,
        "expected one test executable for {}",
        role.name
    );
    let test = tests[0];
    ensure!(
        test.target == "speaker_revision" && test.kind == ["test"] && !test.fresh,
        "expected a freshly linked speaker target"
    );
    let artifact = &test.file;
    let original = executable_record(&artifact.path, &role.target)?;
    ensure!(
        original == *artifact,
        "speaker executable changed after Cargo build"
    );
    fs::copy(&artifact.path, &role.copy)?;
    let copied_sha = sha(&role.copy)?;
    ensure!(
        copied_sha == original.sha256,
        "copied speaker executable differs from Cargo artifact"
    );
    record.measured_binary_sha256 = Some(copied_sha.clone());
    Ok(Probe {
        path: role.copy.clone(),
        sha256: copied_sha,
    })
}

fn listing(root: &Path, probe: &Probe, role: &str) -> Result<()> {
    probe.verify()?;
    let invocation = Invocation {
        binary: &probe.path,
        cwd: root,
        test: TEST,
        list: true,
        backend: None,
        merged: false,
    };
    let result = capture(&invocation)?;
    result.check()?;
    let text = String::from_utf8(result.stdout)?;
    ensure!(
        text.lines().any(|line| line == format!("{TEST}: test")),
        "missing revision probe in {role}"
    );
    probe.verify()
}

fn measurement_record(log: &str, label: &str) -> Result<Value> {
    let mut records = Vec::new();
    for line in log
        .lines()
        .filter(|line| line.contains("speaker revision {"))
    {
        let (_, json) = line
            .split_once("speaker revision ")
            .context("missing speaker record prefix")?;
        records.push(serde_json::from_str::<Value>(json)?);
    }
    ensure!(
        records.len() == 1,
        "missing or duplicate speaker measurement: {label}"
    );
    records.pop().context("missing speaker measurement")
}

fn measure_one(root: &Path, output: &Path, probe: &Probe, round: Round) -> Result<Value> {
    probe.verify()?;
    let invocation = Invocation {
        binary: &probe.path,
        cwd: root,
        test: TEST,
        list: false,
        backend: None,
        merged: false,
    };
    let measured = capture(&invocation)?;
    let bytes = measured.combined();
    fs::write(
        output.join(format!("{}-{}.log", round.label, round.index)),
        &bytes,
    )?;
    measured.check()?;
    probe.verify()?;
    let log = std::str::from_utf8(&bytes)?;
    let record = measurement_record(log, round.label)?;
    let embedding = record["embedding_seconds"]
        .as_f64()
        .context("missing embedding duration")?;
    let peak = &record["peak_rss_kib"];
    ensure!(peak.is_number(), "missing peak RSS");
    println!(
        "{} round {}: {embedding:.4} s, peak RSS {peak} KiB",
        round.label,
        round.index + 1
    );
    Ok(record)
}

#[derive(Clone, Copy)]
struct Round {
    label: &'static str,
    index: usize,
}

fn measurement_schedule() -> impl Iterator<Item = (Round, usize)> {
    (0..7).flat_map(|index| {
        let order = if index % 2 == 0 { [0, 1] } else { [1, 0] };
        order.into_iter().map(move |side| {
            (
                Round {
                    label: ROLES[side],
                    index,
                },
                side,
            )
        })
    })
}

fn measure_pairs(
    root: &Path,
    output: &Path,
    probes: &[Probe; 2],
    report: &mut Value,
) -> Result<()> {
    for (round, side) in measurement_schedule() {
        let record = measure_one(root, output, &probes[side], round)?;
        report[round.label]
            .as_array_mut()
            .context("invalid report rows")?
            .push(record);
        write_json(&output.join("report.json"), report)?;
    }
    checked(
        Command::new("cargo")
            .current_dir(root)
            .args(["run", "--quiet", "--locked", "--manifest-path"])
            .arg(root.join("scripts/benchmarks/performance-tools/Cargo.toml"))
            .args(["--bin", "performance-gates", "--", "speaker-revisions"])
            .arg(output.join("report.json")),
    )
}

struct Comparison<'a> {
    root: &'a Path,
    output: &'a Path,
    harness: &'a [u8],
    revisions: [&'a str; 2],
    check_candidate: bool,
}

impl Comparison<'_> {
    fn role<'a>(&'a self, worktrees: &'a Worktrees, index: usize) -> Result<Role<'a>> {
        let name = ROLES[index];
        let revision = self.revisions[index];
        let target = match crate::runner::reserve(name, revision)? {
            Some(path) => path,
            None => {
                build::target_directory(&self.root.join("target/speaker-builds"), name, revision)?
                    .join(digest(self.harness))
            }
        };
        Ok(Role {
            name,
            source: worktrees.sources()[index],
            revision,
            target,
            log: self.output.join(format!("{name}-build.jsonl")),
            copy: worktrees.directory().join(format!("{name}-probe")),
        })
    }

    fn build_probes(&self, worktrees: &Worktrees, report: &mut Value) -> Result<[Probe; 2]> {
        let roles = [self.role(worktrees, 0)?, self.role(worktrees, 1)?];
        for role in &roles {
            inject(role.source, self.harness)?;
        }
        let records = crate::pair::parallel(|index| build_probe(&roles[index], self.harness))?;
        let mut probes = Vec::new();
        for (role, mut provenance) in roles.iter().zip(records) {
            if let Some(expected) = crate::runner::expected(role.name, role.revision)? {
                ensure!(role.target == expected, "speaker target revision changed");
            }
            report["builds"][role.name] = serde_json::to_value(&provenance)?;
            write_json(&self.output.join("report.json"), report)?;
            let probe = copy_probe(role, &mut provenance)?;
            report["builds"][role.name] = serde_json::to_value(&provenance)?;
            listing(self.root, &probe, role.name)?;
            probes.push(probe);
        }
        probes
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected two probe binaries"))
    }

    fn execute(&self, worktrees: &Worktrees, report: &mut Value) -> Result<()> {
        let probes = self.build_probes(worktrees, report)?;
        if self.check_candidate {
            report["candidate_model_checks"] =
                json!(checks::candidate_checks(self.root, &probes[1])?);
            write_json(&self.output.join("report.json"), report)?;
        }
        measure_pairs(self.root, self.output, &probes, report)
    }
}

pub fn run(root: &Path, args: SpeakerArgs) -> Result<()> {
    let output = absolute(
        &args
            .output
            .unwrap_or_else(|| root.join("target/speaker-revisions")),
    )?;
    fs::create_dir_all(&output)?;
    let probe = fs::read(root.join("scripts/benchmarks/revision-tools/speaker-revision-probe.rs"))?;
    let harness = overlay::driver(&probe);
    let base = immutable_revision(root, &args.base)?;
    let candidate = immutable_revision(root, &args.candidate)?;
    let rustc = Command::new("rustc")
        .current_dir(root)
        .arg("--version")
        .output()?;
    ensure!(rustc.status.success(), "rustc version check failed");
    let mut report = json!({"base_revision":base,"candidate_revision":candidate,"harness_sha256":digest(&harness),
        "probe_sha256":digest(&probe),"rustc":String::from_utf8(rustc.stdout)?.trim(),"base":[],"candidate":[]});
    write_json(&output.join("report.json"), &report)?;
    let worktrees = Worktrees::create(root, [&base, &candidate], "gigastt-speaker-revisions-")?;
    let comparison = Comparison {
        root,
        output: &output,
        harness: &harness,
        revisions: [&base, &candidate],
        check_candidate: args.candidate_model_checks,
    };
    let result = comparison.execute(&worktrees, &mut report);
    worktrees.complete(result)
}

#[cfg(test)]
mod tests;
