//! Prepare and evaluate the frozen long-form stitching corpus.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_quality_tools::{
    LONG_MANIFEST,
    longform::{
        self, CompareOptions, PauseOptions, PerformanceOptions, ResidualOptions, RunOptions,
    },
    prepare::{self, Manifest, Network},
    read_json, repository_root,
};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    Prepare {
        #[arg(long)]
        audio: PathBuf,
    },
    Run(RunOptions),
    Compare(CompareOptions),
    Performance(PerformanceOptions),
    Residuals(ResidualOptions),
    Pause(PauseOptions),
}

fn run(action: Action) -> Result<bool> {
    if let Action::Compare(options) = action {
        return longform::compare(&options);
    }
    let manifest_path = repository_root()?.join(LONG_MANIFEST);
    let manifest: Manifest = read_json(&manifest_path)?;
    match action {
        Action::Prepare { audio } => prepare::prepare(&audio, &manifest, &mut Network::default())?,
        Action::Run(options) => longform::run(&options, &manifest, &manifest_path)?,
        Action::Performance(options) => longform::performance(&options, &manifest)?,
        Action::Residuals(options) => longform::residuals(&options, &manifest)?,
        Action::Pause(options) => longform::pause(&options, &manifest)?,
        Action::Compare(_) => unreachable!(),
    }
    Ok(false)
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
