//! Build the exact opt-in MKL side-load directory from a local wheel.
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Build the pinned GigaAM v4 MKL runtime from a local wheel (no downloads)")]
struct Args {
    /// Exact local Intel MKL wheel.
    wheel: PathBuf,
    /// New runtime directory (parent must exist).
    runtime: PathBuf,
    /// Qualified C compiler executable; defaults to CC or cc.
    #[arg(long)]
    cc: Option<PathBuf>,
    /// Directory containing the repository mkl-profile.json and mkl_bridge.c.
    #[arg(long, default_value = "crates/gigastt-core/src/inference/v4/frontend")]
    source_dir: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cc = args
        .cc
        .or_else(|| std::env::var_os("CC").map(PathBuf::from))
        .unwrap_or_else(|| "cc".into());
    gigastt_container_tools::mkl::build(&args.wheel, &args.runtime, &cc, &args.source_dir)
}
