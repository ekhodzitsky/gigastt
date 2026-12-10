//! Run a local-only, offline diagnostic without publishing private transcripts.
use clap::{CommandFactory, Parser};
use gigastt_benchmark_tools::phrase::{Args, run};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    about = "Local CPU phrase-loss diagnostic. No upload; output contains PRIVATE transcripts."
)]
struct Cli {
    #[arg(long)]
    audio: PathBuf,
    #[arg(long)]
    binary: PathBuf,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long,num_args=1..,required=true,allow_negative_numbers=true)]
    at: Vec<f64>,
    #[arg(long,default_value="e2e_rnnt",value_parser=["rnnt","e2e_rnnt"])]
    variant: String,
    #[arg(long, default_value_t = 6)]
    threads: u32,
    #[arg(long, default_value_t = 300.0)]
    timeout: f64,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if !(1..=64).contains(&cli.threads) || !cli.timeout.is_finite() || cli.timeout <= 0.0 {
        Cli::command()
            .error(
                clap::error::ErrorKind::ValueValidation,
                "threads must be 1..64 and timeout must be finite and positive",
            )
            .exit();
    }
    let args = Args {
        audio: cli.audio,
        binary: cli.binary,
        model_dir: cli.model_dir,
        output: cli.output,
        at: cli.at,
        variant: cli.variant,
        threads: cli.threads,
        timeout: cli.timeout,
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Diagnostic failed: {error:#}\nPartial output is not a completed report.");
            ExitCode::from(1)
        }
    }
}
