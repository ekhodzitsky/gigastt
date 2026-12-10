//! Reconstruct the qualified frontend without ML dependencies.
use anyhow::Result;
use clap::Parser;
use gigastt_model_tools::frontend::extract;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    checkpoint: PathBuf,
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    println!("{}", extract(&args.checkpoint, &args.output)?);
    Ok(())
}
