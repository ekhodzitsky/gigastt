//! Provision the exact pinned RNNT recognition smoke models.
use anyhow::Result;
use clap::{ArgGroup, Parser};
use gigastt_model_tools::{
    recognition::{cache_key, pins, provision},
    repository_root,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(group(ArgGroup::new("mode").required(true).args(["cache_key", "provision"])))]
struct Args {
    #[arg(long)]
    cache_key: bool,
    #[arg(long)]
    provision: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = repository_root()?;
    let pins = pins(&root.join("scripts/benchmarks/asr-tools/asr-performance-assets.json"))?;
    if args.cache_key {
        println!("{}", cache_key(&pins)?);
    } else if let Some(path) = args.provision {
        provision(&root, &path, &pins)?;
    }
    Ok(())
}
