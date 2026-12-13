//! Command-line entry point for model-free packaged binary validation.

use anyhow::{Context, Result};
use clap::Parser;
use gigastt_check_tools::{release, repository_root};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Model-free checks on the exact packaged optional-v4 Linux GNU binary.")]
struct Args {
    #[arg(long, required_unless_present = "binary", conflicts_with = "binary")]
    archive: Option<PathBuf>,
    #[arg(long, required_unless_present = "archive")]
    binary: Option<PathBuf>,
    #[arg(long)]
    version: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let work = tempfile::Builder::new()
        .prefix("gigastt-v4-binary-check-")
        .tempdir()?;
    let binary = if let Some(binary) = args.binary {
        binary.canonicalize()?
    } else {
        let license = repository_root()
            .join("crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.LICENSE");
        release::extract_binary(
            &args.archive.context("archive required")?,
            work.path(),
            &license,
        )?
    };
    release::check_binary(&binary, &args.version, work.path())
}
