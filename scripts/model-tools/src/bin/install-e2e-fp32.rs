//! Install the separate pinned FP32 E2E pack.
use anyhow::Result;
use clap::Parser;
use gigastt_model_tools::fp32::{PINS, install};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    destination: PathBuf,
    #[arg(long)]
    source_dir: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let destination = install(&args.destination, args.source_dir.as_deref(), PINS)?;
    println!("Installed FP32 E2E pack: {}", destination.display());
    println!("Use --model-dir with this directory; the default build runs on CPU.");
    Ok(())
}
