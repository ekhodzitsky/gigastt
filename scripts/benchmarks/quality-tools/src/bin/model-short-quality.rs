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
    result(run())
}

fn result(value: Result<bool>) -> ExitCode {
    match value {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
