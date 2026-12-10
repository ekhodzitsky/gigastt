//! Print the exact qualified external data index for a model export.
use anyhow::Result;
use clap::Parser;
use gigastt_model_tools::external_index::{FILE, STREAM, inventory};
use std::{
    io::{self, Write},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    export_directory: PathBuf,
    #[arg(long)]
    streaming: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let profile = if args.streaming { STREAM } else { FILE };
    io::stdout().write_all(&inventory(&args.export_directory, profile)?)?;
    Ok(())
}
