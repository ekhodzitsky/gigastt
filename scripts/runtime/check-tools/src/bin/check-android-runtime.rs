//! Command-line entry point for Android runtime pin validation.

use anyhow::Result;
use clap::Parser;
use gigastt_check_tools::{android, read_json};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(about = "Check the Android runtime pin against resolved Rust API features and AAR.")]
struct Args {
    #[arg(long)]
    metadata: PathBuf,
    #[arg(long, default_value = "packaging/android/onnxruntime.json")]
    pin: PathBuf,
    #[arg(long)]
    aar: Option<PathBuf>,
}

fn run() -> Result<()> {
    let args = Args::parse();
    let metadata = read_json(&args.metadata)?;
    let pin = read_json(&args.pin)?;
    let requested = android::check(&metadata, &pin, args.aar.as_deref())?;
    println!(
        "Android runtime {} supports resolved Rust API {requested}",
        pin["version"].as_str().unwrap_or_default()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Android runtime validation failed: {error:#}");
            ExitCode::FAILURE
        }
    }
}
