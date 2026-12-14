//! Execute every alternating physical process with the same pinned CPU and fresh graph cache.

use super::{Experiment, report::Report};
use crate::{
    CASES, ROUNDS, TEST,
    affinity::pinned_cpus,
    build::{Built, check_invocation},
    commands, digest, measured_heads,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fs,
    io::{self, Write},
    process::Command,
    time::Duration,
};

const EXCLUDED_ENV: [&str; 4] = ["GIGASTT_", "ORT_", "OMP_", "POLYVOICE_"];

fn environment() -> Vec<(OsString, OsString)> {
    env::vars_os()
        .filter(|(key, _)| {
            !EXCLUDED_ENV
                .iter()
                .any(|prefix| key.to_string_lossy().starts_with(prefix))
        })
        .collect()
}

struct Invocation<'a> {
    head: &'a str,
    side: &'a str,
    index: usize,
}

struct Samples<'a> {
    experiment: &'a Experiment<'a>,
    builds: &'a BTreeMap<String, Built>,
    environment: Vec<(OsString, OsString)>,
}

fn unique_record(log: &str) -> Result<Value> {
    let records = log
        .lines()
        .filter_map(|line| line.strip_prefix("asr revision "))
        .map(serde_json::from_str)
        .collect::<std::result::Result<Vec<Value>, _>>()?;
    ensure!(records.len() == 1, "missing/duplicate ASR measurement");
    records
        .into_iter()
        .next()
        .context("missing ASR measurement")
}

impl Samples<'_> {
    fn command(&self, run: &Invocation<'_>, built: &Built) -> Command {
        let exp = self.experiment;
        let mut command = Command::new(&built.binary);
        command
            .current_dir(&exp.config.root)
            .env_clear()
            .envs(self.environment.iter().map(|(key, value)| (key, value)))
            .env("GIGASTT_ASR_PROBE_MODEL", exp.models.join(run.head))
            .env("GIGASTT_ASR_PROBE_HEAD", run.head)
            .env("GIGASTT_ASR_PROBE_AUDIO", &exp.audio)
            .env(
                "GIGASTT_ASR_PROBE_CACHE",
                exp.temporary
                    .join(format!("cache-{}-{}-{}", run.head, run.side, run.index)),
            )
            .args([
                TEST,
                "--ignored",
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ]);
        command
    }

    fn invocation(&self, run: &Invocation<'_>, built: &Built) -> Result<Value> {
        let exp = self.experiment;
        ensure!(
            digest(&built.binary)? == built.hash,
            "ASR executable changed before measurement"
        );
        let mut command = self.command(run, built);
        let result = commands::capture(&mut command, Duration::from_secs(300))?;
        let log = commands::combined(&result)?;
        fs::write(
            exp.output
                .join(format!("{}-{}-{}.log", run.head, run.side, run.index)),
            &log,
        )?;
        ensure!(
            result.status.success(),
            "ASR probe failed: {}",
            result.status
        );
        check_invocation(&String::from_utf8(result.stdout)?)?;
        ensure!(
            digest(&built.binary)? == built.hash,
            "ASR executable changed during measurement"
        );
        unique_record(&log)
    }

    fn collect(&self, report: &mut Report) -> Result<()> {
        for &head in measured_heads(self.experiment.head)? {
            for index in 0..ROUNDS {
                let order = if index % 2 == 0 {
                    ["base", "candidate"]
                } else {
                    ["candidate", "base"]
                };
                for side in order {
                    let run = Invocation { head, side, index };
                    let built = self.builds.get(side).context("missing ASR role build")?;
                    let record = self.invocation(&run, built)?;
                    report.data["heads"][head][side]
                        .as_array_mut()
                        .context("invalid ASR report")?
                        .push(record.clone());
                    report.save()?;
                    let seconds = record["cases"][CASES[3]]["seconds"]
                        .as_f64()
                        .context("missing long file timing")?;
                    println!(
                        "{head} {side} {}/{ROUNDS}: {seconds:.3}s long file",
                        index + 1
                    );
                    io::stdout().flush()?;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn run(
    exp: &Experiment<'_>,
    report: &mut Report,
    builds: &BTreeMap<String, Built>,
) -> Result<()> {
    pinned_cpus(|cpus| {
        report.data["cpu_affinity"] = json!(cpus);
        let samples = Samples {
            experiment: exp,
            builds,
            environment: environment(),
        };
        samples.collect(report)
    })
}
