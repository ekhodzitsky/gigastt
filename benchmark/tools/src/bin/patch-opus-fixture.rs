//! Regenerate the precise Opus container variants used by decoder tests.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_benchmark_tools::opus_fixture::{
    patch_ogg_input_rate, patch_webm_sampling_frequency, rewrite_live_clusters,
};
use std::{fs, path::PathBuf};

#[derive(Parser)]
#[command(about = "Patch Opus fixture container metadata without changing encoded audio.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Rewrite known-size WebM Clusters to unknown size.
    Clusters { input: PathBuf, output: PathBuf },
    /// Patch the Ogg and WebM capture-rate metadata to 16 kHz.
    RateTags {
        ogg48: PathBuf,
        ogg16: PathBuf,
        webm48: PathBuf,
        webm16: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Clusters { input, output } => {
            let (patched, count) = rewrite_live_clusters(&fs::read(input)?)?;
            fs::write(output, patched)?;
            println!("rewrote {count} clusters to unknown size");
        }
        Command::RateTags {
            ogg48,
            ogg16,
            webm48,
            webm16,
        } => {
            let ogg = patch_ogg_input_rate(&fs::read(ogg48)?)?;
            let webm = patch_webm_sampling_frequency(&fs::read(webm48)?)?;
            fs::write(ogg16, ogg)?;
            fs::write(webm16, webm)?;
            println!("patched OpusHead input rate and WebM SamplingFrequency to 16 kHz");
        }
    }
    Ok(())
}
