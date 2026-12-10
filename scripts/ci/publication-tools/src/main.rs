//! Command-line entry point for repository publication checks.

use clap::Parser;
use gigastt_publication_tools::{Failure, Options, check};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(about = "Reject local tool state and planning material before publication.")]
struct Cli {
    #[arg(long)]
    commit_message_file: Option<PathBuf>,
    #[arg(long = "commit-range")]
    commit_ranges: Vec<String>,
    /// GitHub event JSON (metadata stays data, never shell code).
    #[arg(long)]
    event_file: Option<PathBuf>,
    /// Read Git pre-push ref updates from stdin.
    #[arg(long)]
    pre_push: bool,
    /// Require the PR head and destination to match the current GitHub CI source.
    #[arg(long, requires = "event_file")]
    require_reviewed_pr: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let options = Options {
        commit_message_file: cli.commit_message_file,
        commit_ranges: cli.commit_ranges,
        event_file: cli.event_file,
        pre_push: cli.pre_push,
        require_reviewed_pr: cli.require_reviewed_pr,
    };
    match check(&options) {
        Ok(errors) if errors.is_empty() => {
            println!("Publication check passed.");
            ExitCode::SUCCESS
        }
        Ok(errors) => {
            eprintln!("{}", errors.join("\n"));
            ExitCode::from(1)
        }
        Err(Failure::ReviewedPr) => {
            eprintln!("{}", Failure::ReviewedPr);
            ExitCode::from(1)
        }
        Err(failure) => {
            eprintln!("Publication check could not complete ({failure}).");
            ExitCode::from(2)
        }
    }
}
