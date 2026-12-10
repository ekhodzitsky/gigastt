//! Validate the manually selected Homebrew release tag.
use anyhow::Result;
use clap::Parser;
use gigastt_release_tools::{finish, version_tag, write_outputs};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    tag: String,
    #[arg(long)]
    output: PathBuf,
}

fn run(args: Args) -> Result<()> {
    version_tag(&args.tag)?;
    write_outputs(&args.output, &[("tag", &args.tag)])
}

fn main() {
    finish(run(Args::parse()), "Homebrew release selection failed");
}
