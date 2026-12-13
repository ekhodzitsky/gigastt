//! Check local lifecycle smoke responses using native JSON validation.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_check_tools::{lifecycle, read_json};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    Ready { health: PathBuf, ready: PathBuf },
    Transcript { body: PathBuf, label: String },
}

fn main() -> Result<()> {
    match Args::parse().command {
        Mode::Ready { health, ready } => {
            lifecycle::ready(&read_json(&health)?, &read_json(&ready)?)
        }
        Mode::Transcript { body, label } => {
            println!("{}", lifecycle::transcript(&read_json(&body)?, &label)?);
            Ok(())
        }
    }
}
