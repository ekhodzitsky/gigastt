//! Fail closed on missing measurements, regressions, or unverified releases.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_performance_tools::{
    criterion,
    paired::{self, Comparison},
    read_json, release, speaker,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "performance-gates",
    about = "Require measured performance and validated release gates"
)]
struct Cli {
    #[command(subcommand)]
    command: Gate,
}

#[derive(Subcommand)]
enum Gate {
    /// Historical Criterion reports.
    Criterion {
        directory: PathBuf,
    },
    /// Required production comparison.
    CriterionPaired {
        directory: PathBuf,
        tokenizer_directory: PathBuf,
        #[arg(long)]
        base: String,
        #[arg(long)]
        candidate: String,
        #[arg(
            long,
            help = "Require exactly the seven non-tokenizer executables (no shadow build)"
        )]
        retained_only: bool,
    },
    SpeakerRevisions {
        report: PathBuf,
    },
    Release {
        commit: String,
    },
}

fn run(gate: Gate) -> Result<()> {
    match gate {
        Gate::Criterion { directory } => {
            let count = criterion::check_criterion(&directory)?;
            criterion::check_tokenizer_order(&directory)?;
            println!("Validated {count} benchmark comparisons and tokenizer order controls");
        }
        Gate::CriterionPaired {
            directory,
            tokenizer_directory,
            base,
            candidate,
            retained_only,
        } => {
            let comparison = Comparison {
                root: &directory,
                paired: &tokenizer_directory,
                revisions: [&base, &candidate],
                retained_only,
            };
            let count = paired::check_paired_criterion(&comparison)?;
            println!("Validated {count} benchmark comparisons and paired tokenizer controls");
        }
        Gate::SpeakerRevisions { report } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&speaker::check_speaker_revisions(&read_json(
                    &report
                )?)?)?
            );
        }
        Gate::Release { commit } => {
            let run = release::verify_commit(&std::env::var("GITHUB_REPOSITORY")?, &commit)?;
            println!("Release commit {commit} validated by CI run {run}");
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run(Cli::parse().command) {
        eprintln!("performance/release gate failed: {error:#}");
        std::process::exit(1);
    }
}
