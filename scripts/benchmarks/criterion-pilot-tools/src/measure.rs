//! Preserve each process log and require complete raw Criterion sample and estimate files.

use crate::{Artifact, diagnostics::number, mkdir_new, read_json};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs::File,
    path::Path,
    process::Command,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use wait_timeout::ChildExt;

pub const FLAGS: [&str; 11] = [
    "--bench",
    "--noplot",
    "--save-baseline",
    "main",
    "--exact",
    "--sample-size",
    "10",
    "--warm-up-time",
    "1",
    "--measurement-time",
    "1",
];

pub fn read_measurement(home: &Path, case: &str) -> Result<Value> {
    let baseline = home.join(case).join("main");
    let sample = read_json(&baseline.join("sample.json"))?;
    for field in ["iters", "times"] {
        let values = sample[field]
            .as_array()
            .context("missing raw Criterion sample")?;
        ensure!(
            values.len() == 10,
            "expected ten {field} in {}",
            baseline.display()
        );
        for value in values {
            number(value)?;
        }
    }
    let estimate = read_json(&baseline.join("estimates.json"))?;
    let mean = &estimate["mean"]["point_estimate"];
    number(mean)?;
    Ok(mean.clone())
}

fn epoch() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

/// Invoke the immutable benchmark once with the same flags and isolated CRITERION_HOME.
pub fn measure(binary: &Artifact, case: &str, home: &Path, cwd: &Path) -> Result<Value> {
    mkdir_new(home)?;
    let path = binary.path.to_str().context("invalid executable path")?;
    let mut argv = vec![path];
    argv.extend(FLAGS);
    argv.push(case);
    let start = epoch()?;
    let log = File::create(home.join("process.log"))?;
    let mut process = Command::new(path)
        .args(&argv[1..])
        .current_dir(cwd)
        .env("CRITERION_HOME", home)
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    let Some(status) = process.wait_timeout(Duration::from_secs(60))? else {
        process.kill()?;
        process.wait()?;
        bail!("Criterion pilot measurement timed out after 60 seconds");
    };
    ensure!(
        status.success(),
        "Criterion pilot measurement failed: {status}"
    );
    let mean = read_measurement(home, case)?;
    Ok(
        json!({"mean_ns":mean,"started_epoch":start,"finished_epoch":epoch()?,
        "binary_sha256":binary.sha256,"argv":argv}),
    )
}
