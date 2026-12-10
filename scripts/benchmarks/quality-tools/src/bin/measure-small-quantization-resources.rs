//! Balanced one-job CPU/resource comparison on pinned multilingual inputs.
use clap::Parser;
use gigastt_quality_tools::{repository_root, resources};
use std::process::ExitCode;

fn main() -> ExitCode {
    let options = resources::Options::parse();
    match repository_root().and_then(|root| resources::run(&root, options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
