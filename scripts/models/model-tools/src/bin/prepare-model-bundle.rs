//! Build both recognized model heads from the pinned release manifest.
use anyhow::Result;
use clap::Parser;
use gigastt_model_tools::{bundle::prepare, repository_root};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    binary: PathBuf,
    #[arg(long)]
    root: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let manifest = repository_root()?.join("benchmark/model-release.json");
    println!("{}", prepare(&args.binary, &args.root, &manifest)?);
    Ok(())
}
