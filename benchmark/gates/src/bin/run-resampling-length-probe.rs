//! Run the independently built synthetic resampling probe.
use anyhow::Result;
use clap::Parser;
use gigastt_benchmark_gates::resampling::{default_cache, repository, run};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    cache: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cache = match args.cache {
        Some(cache) => cache,
        None => default_cache()?,
    };
    run(&repository()?, &cache)
}
