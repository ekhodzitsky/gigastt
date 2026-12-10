//! Measure frozen Golos short-form evidence for both model heads.
use clap::Parser;
use gigastt_quality_tools::{repository_root, short};
use std::process::ExitCode;

fn main() -> ExitCode {
    let options = short::Options::parse();
    match repository_root().and_then(|root| short::run(&root, options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
