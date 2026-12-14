//! Fail closed on missing measurements, regressions, or unverified releases.
use anyhow::Result;
use clap::{Parser, Subcommand};
use gigastt_performance_tools::{
    criterion,
    paired::{self, Comparison, Shard},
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

#[derive(clap::Args)]
struct Reports {
    directory: PathBuf,
    tokenizer_directory: PathBuf,
    #[arg(long)]
    base: String,
    #[arg(long)]
    candidate: String,
}

impl Reports {
    fn comparison(&self, retained_only: bool) -> Comparison<'_> {
        Comparison {
            root: &self.directory,
            paired: &self.tokenizer_directory,
            revisions: [&self.base, &self.candidate],
            retained_only,
        }
    }
}

#[derive(Subcommand)]
enum Gate {
    /// Historical Criterion reports.
    Criterion {
        directory: PathBuf,
    },
    /// Required production comparison.
    CriterionPaired {
        #[command(flatten)]
        reports: Reports,
        #[arg(
            long,
            help = "Require exactly the seven non-tokenizer executables (no shadow build)"
        )]
        retained_only: bool,
    },
    /// Validate one independent partition on its measurement host.
    CriterionShard {
        #[command(flatten)]
        reports: Reports,
        #[arg(long, value_enum)]
        shard: Shard,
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
            reports,
            retained_only,
        } => {
            let count = paired::check_paired_criterion(&reports.comparison(retained_only))?;
            println!("Validated {count} benchmark comparisons and paired tokenizer controls");
        }
        Gate::CriterionShard { reports, shard } => {
            let count = paired::check_shard(&reports.comparison(true), shard)?;
            println!("Validated {count} comparisons in the selected shard");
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
