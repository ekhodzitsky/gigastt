//! Opt-in cached-load evidence, never a substitute for the mandatory gate.
use crate::{
    check_host, host_receipt,
    native::{self, BuildMode, BuildSpec, Measurement, Probe},
    pilot::{self, ARMS, cache},
    revisions,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use gigastt_revision_tools::{absolute, digest, sha, worktrees::Worktrees, write_json};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
pub struct PilotArgs {
    #[arg(long)]
    pub base: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

struct Driver<'a> {
    root: &'a Path,
    output: &'a Path,
    revisions: [&'a str; 2],
    harness: &'a [u8],
    flags: &'a str,
    started: Instant,
}

struct Arm<'a> {
    name: &'static str,
    probe: &'a Probe,
    model: PathBuf,
}

impl Arm<'_> {
    fn cache(&self) -> Result<PathBuf> {
        Ok(self
            .model
            .parent()
            .context("missing model directory")?
            .join("compiled_cache"))
    }

    fn measure(&self, driver: &Driver<'_>, phase: &str, label: &str) -> Result<Value> {
        self.probe.verify()?;
        let binary_sha = sha(&self.probe.binary)?;
        let start = Instant::now();
        let log = driver.output.join(format!("{}-{label}.log", self.name));
        let data = Measurement {
            root: driver.root,
            probe: self.probe,
            model: &self.model,
            log: &log,
            phase: Some(phase),
        }
        .run()?;
        Ok(json!({"data":data,"binary_sha256":binary_sha,
            "started_offset_seconds":start.duration_since(driver.started).as_secs_f64(),
            "wall_seconds":start.elapsed().as_secs_f64()}))
    }
}

fn source_hash(root: &Path, paths: &[&str]) -> Result<(String, Value)> {
    let mut hashes = BTreeMap::new();
    for path in paths {
        hashes.insert(*path, sha(&root.join(path))?);
    }
    let text = hashes
        .iter()
        .map(|(path, hash)| format!("{path}\0{hash}\n"))
        .collect::<String>();
    Ok((digest(text.as_bytes()), serde_json::to_value(hashes)?))
}

fn driver_receipt(root: &Path, report: &mut Value) -> Result<()> {
    let driver = [
        "scripts/Cargo.toml",
        "scripts/Cargo.lock",
        "scripts/benchmarks/objc-tools/Cargo.toml",
        "scripts/benchmarks/objc-tools/src/lib.rs",
        "scripts/benchmarks/objc-tools/src/cached_driver.rs",
        "scripts/benchmarks/objc-tools/src/native/mod.rs",
        "scripts/benchmarks/objc-tools/src/native/build.rs",
        "scripts/benchmarks/objc-tools/src/native/capture.rs",
        "scripts/benchmarks/objc-tools/src/native/model.rs",
        "scripts/benchmarks/objc-tools/src/bin/compare-objc-cached-load.rs",
        "scripts/benchmarks/revision-tools/src/lib.rs",
        "scripts/maintenance/tool-support/Cargo.toml",
        "scripts/maintenance/tool-support/src/lib.rs",
        "scripts/maintenance/tool-support/src/report.rs",
        "scripts/benchmarks/revision-tools/src/worktrees.rs",
        "scripts/benchmarks/revision-tools/src/build.rs",
    ];
    let validation = [
        "scripts/benchmarks/objc-tools/src/pilot/mod.rs",
        "scripts/benchmarks/objc-tools/src/pilot/cache.rs",
    ];
    let (digest, hashes) = source_hash(root, &driver)?;
    report["driver_sha256"] = json!(digest);
    report["driver_sources"] = hashes;
    let (digest, hashes) = source_hash(root, &validation)?;
    report["validation_sha256"] = json!(digest);
    report["validation_sources"] = hashes;
    Ok(())
}

impl Driver<'_> {
    fn save(&self, report: &mut Value) -> Result<()> {
        report["elapsed_seconds"] = json!(self.started.elapsed().as_secs_f64());
        write_json(&self.output.join("report.json"), report)
    }

    fn build_probes(&self, worktrees: &Worktrees, report: &mut Value) -> Result<[Probe; 2]> {
        let mut probes = Vec::new();
        let sources = worktrees.sources();
        for (index, arm) in ["base", "candidate"].into_iter().enumerate() {
            let spec = BuildSpec {
                root: self.root,
                tree: sources[index],
                temp: worktrees.directory(),
                output: self.output,
                arm,
                revision: self.revisions[index],
                harness: self.harness,
                mode: BuildMode::Pilot { flags: self.flags },
            };
            let probe = native::build_probe(&spec)?;
            report["builds"][arm] = probe.provenance.clone();
            self.save(report)?;
            probes.push(probe);
        }
        probes
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing pilot probes"))
    }

    fn arms<'a>(
        package: &Path,
        temp: &Path,
        probes: &'a [Probe; 2],
        report: &mut Value,
    ) -> Result<[Arm<'a>; 4]> {
        let mut arms = Vec::new();
        for (index, name) in ARMS.into_iter().enumerate() {
            let probe = &probes[if index == 1 { 1 } else { 0 }];
            let model = native::model_link(package, temp, name)?;
            report["binary_sha256"][name] = json!(probe.sha256);
            arms.push(Arm { name, probe, model });
        }
        arms.try_into()
            .map_err(|_| anyhow::anyhow!("missing pilot arm"))
    }

    fn prime(&self, arms: &[Arm<'_>; 4], report: &mut Value) -> Result<()> {
        for arm in &arms[..2] {
            report["prime"][arm.name] = arm.measure(self, "prime", "prime")?;
            self.save(report)?;
        }
        let base = arms[0].cache()?;
        for arm in &arms[2..] {
            cache::copy_cache(&base, &arm.cache()?)?;
        }
        report["cache_before"] = snapshots(arms)?;
        self.save(report)
    }

    fn measure(&self, arms: &[Arm<'_>; 4], report: &mut Value) -> Result<()> {
        for row in pilot::schedule() {
            let name = row.name();
            let arm = arms
                .iter()
                .find(|arm| arm.name == name)
                .context("missing scheduled pilot arm")?;
            let mut record =
                arm.measure(self, row.phase, &format!("{}-{}", row.phase, row.index))?;
            record["phase"] = json!(row.phase);
            record["round"] = json!(row.index);
            record["group"] = json!(row.group);
            record["arm"] = json!(row.arm);
            report["samples"]
                .as_array_mut()
                .context("missing pilot samples")?
                .push(record);
            self.save(report)?;
            println!(
                "{}: {} {} pair {} complete",
                row.phase,
                row.group,
                row.arm,
                row.index + 1
            );
        }
        report["cache_after"] = snapshots(arms)?;
        self.save(report)?;
        report["summary"] = pilot::validate(report)?;
        report["complete"] = json!(true);
        self.save(report)?;
        println!("{}", serde_json::to_string_pretty(&report["summary"])?);
        Ok(())
    }

    fn execute(&self, worktrees: &Worktrees, report: &mut Value) -> Result<()> {
        let temp = worktrees.directory();
        let package = native::download_model(self.root, temp)?;
        let probes = self.build_probes(worktrees, report)?;
        let arms = Self::arms(&package, temp, &probes, report)?;
        self.save(report)?;
        self.prime(&arms, report)?;
        self.measure(&arms, report)
    }
}

fn snapshots(arms: &[Arm<'_>; 4]) -> Result<Value> {
    let mut values = json!({});
    for arm in arms {
        values[arm.name] = cache::snapshot(&arm.cache()?)?;
    }
    Ok(values)
}

fn initial_report(root: &Path, revisions: &[String; 2], harness: &[u8]) -> Result<Value> {
    let mut report = host_receipt(root, revisions, &digest(harness))?;
    driver_receipt(root, &mut report)?;
    report["diagnostic_only"] = json!(true);
    report["complete"] = json!(false);
    for key in [
        "builds",
        "binary_sha256",
        "prime",
        "cache_before",
        "cache_after",
    ] {
        report[key] = json!({});
    }
    report["samples"] = json!([]);
    Ok(report)
}

pub fn run(root: &Path, args: PilotArgs) -> Result<()> {
    let revisions = revisions(root, &args.base)?;
    check_host(root)?;
    let output = absolute(
        &args
            .output
            .unwrap_or_else(|| root.join("target/objc-cached-load-pilot")),
    )?;
    ensure!(
        !output.exists() && !output.is_symlink(),
        "pilot comparison output already exists"
    );
    fs::create_dir_all(output.parent().context("missing output parent")?)?;
    fs::create_dir(&output)?;
    let harness = fs::read(root.join("scripts/benchmarks/objc-tools/objc-cached-load-probe.rs"))?;
    let mut report = initial_report(root, &revisions, &harness)?;
    let started = Instant::now();
    report["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    write_json(&output.join("report.json"), &report)?;
    let environment = native::build_env(root)?;
    let driver = Driver {
        root,
        output: &output,
        revisions: revisions.each_ref().map(String::as_str),
        harness: &harness,
        flags: &environment.flags,
        started,
    };
    report["common_compiler_runtime"] = json!(environment.archive);
    report["common_compiler_runtime_sha256"] = json!(sha(&environment.archive)?);
    report["common_encoded_rustflags"] = json!(environment.flags);
    driver.save(&mut report)?;
    let worktrees = Worktrees::create(root, driver.revisions, "gigastt-objc-cached-load-pilot-")?;
    let result = driver.execute(&worktrees, &mut report);
    worktrees.complete(result)
}
