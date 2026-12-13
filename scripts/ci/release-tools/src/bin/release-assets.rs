//! List required release assets or normalize verified checksums.
use anyhow::Result;
use clap::{ArgGroup, Parser};
use gigastt_release_tools::{assets, finish};
use std::path::PathBuf;

#[derive(Parser)]
#[command(group(ArgGroup::new("mode").required(true).args(["signed", "unsigned", "normalize_checksums"])))]
struct Args {
    directory: PathBuf,
    #[arg(long)]
    signed: bool,
    #[arg(long)]
    unsigned: bool,
    #[arg(long, value_name = "TAG")]
    normalize_checksums: Option<String>,
}

fn run(args: Args) -> Result<()> {
    if let Some(tag) = args.normalize_checksums {
        assets::normalize(&args.directory, &tag)
    } else {
        for path in assets::assets(&args.directory, args.signed)? {
            println!("{}", path.display());
        }
        Ok(())
    }
}

fn main() {
    finish(run(Args::parse()), "Release asset validation failed");
}
