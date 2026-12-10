//! CLI for building and verified installation of the standalone multilingual small pack.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_small_pack_tools::{build_archive, install_archive, install_url};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Build and securely install the standalone selective-precision small pack")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build from the pinned validated local weights.
    Build {
        #[arg(long)]
        encoder: PathBuf,
        #[arg(long)]
        vocab: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Verify and atomically install into a separate directory.
    Install {
        #[arg(long, required_unless_present = "url", conflicts_with = "url")]
        archive: Option<PathBuf>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        destination: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Build {
            encoder,
            vocab,
            output,
        } => {
            println!("{}", build_archive(&encoder, &vocab, &output)?);
        }
        Command::Install {
            archive,
            url,
            sha256,
            destination,
        } => {
            let installed = match (archive, url) {
                (Some(path), None) => install_archive(&path, &sha256, &destination)?,
                (None, Some(url)) => install_url(&url, &sha256, &destination)?,
                _ => anyhow::bail!("Supply exactly one archive or URL"),
            };
            println!("{}", installed.display());
        }
    }
    Ok(())
}
