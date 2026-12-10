//! Reproduce frozen targeted seam capital changes.
use clap::Parser;
use gigastt_quality_tools::{repository_root, stitch};
use std::process::ExitCode;

fn main() -> ExitCode {
    let options = stitch::ReproduceOptions::parse();
    match repository_root().and_then(|root| stitch::reproduce(&root, options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
