//! Run the mandatory affected-only Core ML bridge revision comparison.
use super::{affected, validate};
use crate::{
    ROLES, check_host, host_receipt,
    native::{self, BuildMode, BuildSpec, Measurement, Probe},
    revisions,
};
use anyhow::{Context, Result};
use clap::Parser;
use gigastt_revision_tools::{absolute, digest, worktrees::Worktrees, write_json};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
pub struct GateArgs {
    #[arg(long)]
    pub base: String,
    #[arg(long)]
    pub affected_only: bool,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

struct Comparison<'a> {
    root: &'a Path,
    output: &'a Path,
    revisions: [&'a str; 2],
    harness: &'a [u8],
}

impl Comparison<'_> {
    fn probes(&self, worktrees: &Worktrees, report: &mut Value) -> Result<[Probe; 2]> {
        let mut probes = Vec::new();
        let sources = worktrees.sources();
        // The baseline may predate ANE compiler-rt discovery in gigastt-core.
        // Use the selected toolchain archive for both release probes.
        let environment = native::build_env(self.root)?;
        for (index, arm) in ROLES.into_iter().enumerate() {
            let spec = BuildSpec {
                root: self.root,
                tree: sources[index],
                temp: worktrees.directory(),
                output: self.output,
                arm,
                revision: self.revisions[index],
                harness: self.harness,
                mode: BuildMode::Gate {
                    flags: &environment.flags,
                },
            };
            let probe = native::build_probe(&spec)?;
            report["builds"][arm] = probe.provenance.clone();
            self.save(report)?;
            probes.push(probe);
        }
        probes
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing native probe"))
    }

    fn save(&self, report: &Value) -> Result<()> {
        write_json(&self.output.join("report.json"), report)
    }

    fn execute(&self, worktrees: &Worktrees, report: &mut Value) -> Result<()> {
        let temp = worktrees.directory();
        let package = native::download_model(self.root, temp)?;
        let probes = self.probes(worktrees, report)?;
        let models = [
            native::model_link(&package, temp, "base")?,
            native::model_link(&package, temp, "candidate")?,
        ];
        self.measure(&probes, &models, report)
    }

    fn measure(
        &self,
        probes: &[Probe; 2],
        models: &[PathBuf; 2],
        report: &mut Value,
    ) -> Result<()> {
        for (index, arm) in ROLES.into_iter().enumerate() {
            report["prime"][arm] =
                self.measure_one(&probes[index], &models[index], &format!("{arm}-prime"))?;
            self.save(report)?;
        }
        for round in 0..7 {
            let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for index in order {
                let arm = ROLES[index];
                let value =
                    self.measure_one(&probes[index], &models[index], &format!("{arm}-{round}"))?;
                report[arm]
                    .as_array_mut()
                    .context("missing gate report rows")?
                    .push(value);
                self.save(report)?;
                println!("{arm} paired round {} complete", round + 1);
            }
        }
        report["summary"] = validate(report)?;
        self.save(report)?;
        println!("{}", serde_json::to_string_pretty(&report["summary"])?);
        Ok(())
    }

    fn measure_one(&self, probe: &Probe, model: &Path, label: &str) -> Result<Value> {
        let log = self.output.join(format!("{label}.log"));
        Measurement {
            root: self.root,
            probe,
            model,
            log: &log,
            phase: None,
        }
        .run()
    }
}

pub fn run(root: &Path, args: GateArgs) -> Result<()> {
    let revisions = revisions(root, &args.base)?;
    let changed = affected(root, &revisions[0], &revisions[1])?;
    if args.affected_only {
        println!("changed={changed}");
        return Ok(());
    }
    if !changed {
        println!(
            "Objective-C dependencies and bridge unchanged; no model download or benchmark needed."
        );
        return Ok(());
    }
    check_host(root)?;
    let output = absolute(
        &args
            .output
            .unwrap_or_else(|| root.join("target/objc-revisions")),
    )?;
    fs::create_dir_all(&output)?;
    let harness = fs::read(root.join("scripts/benchmarks/objc-tools/objc-revision-probe.rs"))?;
    let mut report = host_receipt(root, &revisions, &digest(&harness))?;
    report["prime"] = json!({});
    report["base"] = json!([]);
    report["candidate"] = json!([]);
    report["builds"] = json!({});
    write_json(&output.join("report.json"), &report)?;
    let comparison = Comparison {
        root,
        output: &output,
        revisions: revisions.each_ref().map(String::as_str),
        harness: &harness,
    };
    let worktrees = Worktrees::create(root, comparison.revisions, "gigastt-objc-revisions-")?;
    let result = comparison.execute(&worktrees, &mut report);
    worktrees.complete(result)
}
