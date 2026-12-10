//! Opt-in paired Criterion diagnostic binary.

use anyhow::Result;
use clap::Parser;
use gigastt_criterion_pilot_tools::{repository_root, run};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    provenance: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Cli::parse();
    run(&args.provenance, &args.output, &repository_root()?)
}
