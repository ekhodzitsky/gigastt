//! Verify the standalone small multilingual pack against frozen native screening.
use anyhow::Result;
use clap::Parser;
use gigastt_small_pack_tools::smoke;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    binary: PathBuf,
    #[arg(long)]
    pack: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    smoke::run(&args.binary, &args.pack, &args.output)
}
