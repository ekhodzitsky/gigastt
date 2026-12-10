//! Exact candidate oracle/resource checks precede all measurement pairs.
use super::{
    Probe,
    capture::{self, Captured, Invocation},
};
use crate::sha;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

pub const ORACLE: &str =
    "inference::diarization::model_tests::test_speaker_quality_and_latency_against_cpu_oracle";
pub const RESOURCE: &str = "inference::diarization::model_tests::test_speaker_resource_probe";
const FORBIDDEN: [&str; 6] = [
    "POLYVOICE_SESSION_POOL_SIZE",
    "POLYVOICE_INTRA_THREADS",
    "LD_PRELOAD",
    "LD_AUDIT",
    "ORT_DYLIB_PATH",
    "GIGASTT_SPEAKER_RESOURCE_BACKEND",
];

pub(super) fn reject_overrides(present: impl Fn(&str) -> bool) -> Result<()> {
    for name in FORBIDDEN {
        ensure!(
            !present(name),
            "unexpected speaker check environment override: {name}"
        );
    }
    Ok(())
}

fn verify_listing(stdout: &[u8], test: &str) -> Result<()> {
    let text = std::str::from_utf8(stdout)?;
    let lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    ensure!(
        lines == [format!("{test}: test").as_str(), "1 test, 0 benchmarks"],
        "missing or additional candidate speaker test: {test}"
    );
    Ok(())
}

fn verify_result(log: &str, test: &str) -> Result<()> {
    let marker = format!("test {test} ...");
    let expected = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;";
    ensure!(
        log.lines().filter(|line| *line == "running 1 test").count() == 1
            && log.lines().filter(|line| line.starts_with(&marker)).count() == 1
            && log
                .lines()
                .filter(|line| line.starts_with(expected))
                .count()
                == 1,
        "candidate speaker test did not complete exactly once: {test}"
    );
    Ok(())
}

fn show(log: &str) -> Result<()> {
    let mut stdout = io::stdout().lock();
    write!(stdout, "{log}")?;
    if !log.ends_with('\n') {
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}

struct Check<'a> {
    test: &'a str,
    backend: Option<&'a str>,
    log_name: &'a str,
}

fn run_check(
    root: &Path,
    probe: &Probe,
    check: &Check<'_>,
    run: &mut impl FnMut(&Invocation<'_>) -> Result<Captured>,
) -> Result<Value> {
    probe
        .verify()
        .context("candidate speaker executable differs from build receipt")?;
    let mut invocation = Invocation {
        binary: &probe.path,
        cwd: root,
        test: check.test,
        backend: check.backend,
        merged: true,
        list: true,
    };
    let listed = run(&invocation)?;
    listed.check()?;
    verify_listing(&listed.stdout, check.test)?;
    probe
        .verify()
        .context("candidate speaker executable changed after listing")?;
    invocation.list = false;
    let measured = run(&invocation)?;
    let path = root.join(check.log_name);
    finish_check(&path, probe, check, &measured)
}

fn finish_check(
    path: &Path,
    probe: &Probe,
    check: &Check<'_>,
    measured: &Captured,
) -> Result<Value> {
    fs::write(path, &measured.stdout)?;
    if measured.timed_out {
        measured.check()?;
    }
    let log = std::str::from_utf8(&measured.stdout)?;
    show(log)?;
    measured.check()?;
    verify_result(log, check.test)?;
    probe
        .verify()
        .context("candidate speaker executable changed during test")?;
    Ok(
        json!({"test":check.test,"backend":check.backend,"binary_sha256":probe.sha256,"log_sha256":sha(path)?}),
    )
}

pub(super) fn candidate_checks(root: &Path, probe: &Probe) -> Result<Vec<Value>> {
    reject_overrides(|name| std::env::var_os(name).is_some())?;
    candidate_checks_with(root, probe, &mut capture::capture)
}

pub(super) fn candidate_checks_with(
    root: &Path,
    probe: &Probe,
    run: &mut impl FnMut(&Invocation<'_>) -> Result<Captured>,
) -> Result<Vec<Value>> {
    let checks = [
        Check {
            test: ORACLE,
            backend: None,
            log_name: "speaker-performance.log",
        },
        Check {
            test: RESOURCE,
            backend: Some("production"),
            log_name: "speaker-resources-production.log",
        },
        Check {
            test: RESOURCE,
            backend: Some("legacy-tract"),
            log_name: "speaker-resources-legacy-tract.log",
        },
    ];
    let mut records = Vec::new();
    for check in checks {
        records.push(run_check(root, probe, &check, run)?);
    }
    Ok(records)
}

use anyhow::Context;

#[cfg(test)]
mod tests;
