//! Measure and verify cold/warm long-form model quality.
use clap::Parser;
use gigastt_quality_tools::{quality, repository_root};
use std::process::ExitCode;

fn main() -> ExitCode {
    let options = quality::Options::parse();
    gigastt_quality_tools::gate_exit(
        repository_root().and_then(|root| quality::run(&root, options)),
    )
}
