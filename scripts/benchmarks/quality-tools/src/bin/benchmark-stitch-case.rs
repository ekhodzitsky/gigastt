//! Paired quality/casing and warm REST latency measurements.
use clap::Parser;
use gigastt_quality_tools::{repository_root, stitch};
use std::process::ExitCode;

fn main() -> ExitCode {
    let options = stitch::Options::parse();
    match repository_root().and_then(|root| stitch::run(&root, options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
