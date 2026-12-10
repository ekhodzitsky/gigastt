//! Source pin and notice verification, with optional staging.

use anyhow::Result;
use clap::{ArgGroup, Parser};
use gigastt_notice_tools::{repository_root, stage, verified_payloads};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Verify and stage pinned Opura, Syom and Unlace notices",
    group = ArgGroup::new("operation").required(true).args(["stage", "verify_only"]))]
struct Args {
    stage: Option<PathBuf>,
    #[arg(long)]
    verify_only: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = repository_root();
    match args.stage {
        Some(destination) => stage(&root, &destination),
        None => {
            verified_payloads(&root)?;
            Ok(())
        }
    }
}
