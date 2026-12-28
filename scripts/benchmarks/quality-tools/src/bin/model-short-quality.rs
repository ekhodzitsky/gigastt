//! Checked-in short-form model publication evidence gate.
use anyhow::Result;
use gigastt_quality_tools::{repository_root, short};
use std::process::ExitCode;

fn run() -> Result<bool> {
    let failures = short::check_repository(&repository_root()?)?;
    for failure in &failures {
        eprintln!("{failure}");
    }
    Ok(!failures.is_empty())
}

fn main() -> ExitCode {
    gigastt_quality_tools::gate_exit(run())
}
