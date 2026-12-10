//! Verify notice membership in a binding archive.

use anyhow::Result;
use clap::Parser;
use gigastt_notice_tools::{check_archive, repository_root};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Verify that a binding archive preserves the complete decoder notices")]
struct Args {
    archive: PathBuf,
    #[arg(long, default_value = "")]
    prefix: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    check_archive(&repository_root(), &args.archive, &args.prefix)
}
