//! Pin a formula only after validating all release checksum entries.
use anyhow::Result;
use clap::Parser;
use gigastt_release_tools::{finish, homebrew};
use std::{fs, path::PathBuf};

#[derive(Parser)]
struct Args {
    tag: String,
    checksums: PathBuf,
    #[arg(long, default_value = "Formula/gigastt.rb")]
    formula: PathBuf,
}

fn run(args: Args) -> Result<()> {
    let formula = fs::read_to_string(&args.formula)?;
    let sums = fs::read_to_string(args.checksums)?;
    let updated = homebrew::rewrite(&formula, &args.tag, &sums)?;
    fs::write(args.formula, updated)?;
    Ok(())
}

fn main() {
    finish(run(Args::parse()), "Homebrew formula update failed");
}
