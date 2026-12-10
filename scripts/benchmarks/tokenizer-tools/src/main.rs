//! Hosted tokenizer comparison and raw validation CLI.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_tokenizer_tools::{
    identity::Repository,
    measure::{self, MeasureArgs},
    receipts, repository_root,
};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    Measure(MeasureArgs),
    Validate {
        output: PathBuf,
        #[arg(long)]
        base: String,
        #[arg(long)]
        candidate: String,
    },
    #[cfg(target_os = "linux")]
    #[command(hide = true)]
    Driver(gigastt_tokenizer_tools::driver::DriverArgs),
}

fn run(action: Action) -> Result<()> {
    match action {
        Action::Measure(args) => measure::run(&Repository::new(&repository_root()?), args),
        Action::Validate {
            output,
            base,
            candidate,
        } => {
            let result = receipts::validate(
                &Repository::new(&repository_root()?),
                &output,
                &base,
                &candidate,
            )?;
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        #[cfg(target_os = "linux")]
        Action::Driver(args) => gigastt_tokenizer_tools::driver::run(args),
    }
}

fn main() {
    if let Err(error) = run(Cli::parse().command) {
        eprintln!("tokenizer comparison failed: {error:#}");
        std::process::exit(1);
    }
}
