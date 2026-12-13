//! Compare two frozen measurements and emit the original gate diagnostics.
use anyhow::{Context, Result};
use clap::Parser;
use gigastt_benchmark_gates::{dual_constraint, read_json};
use serde_json::Value;
use std::{fs, path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(about = "Dual-constraint gate: quality, RAM, multi-run RTF.")]
struct Cli {
    #[arg(long)]
    freeze: PathBuf,
    #[arg(long)]
    post: PathBuf,
    /// Write the stretch gap note to this file.
    #[arg(long)]
    stretch_note: Option<PathBuf>,
}

fn run(cli: Cli) -> Result<ExitCode> {
    let freeze: Value = read_json(&cli.freeze)?;
    let post: Value = read_json(&cli.post)?;
    let failures = dual_constraint::compare(&freeze, &post)?;
    let note = dual_constraint::stretch_note(&freeze, &post)?;
    println!("{note}");
    if let Some(path) = cli.stretch_note {
        fs::write(&path, format!("{note}\n"))
            .with_context(|| format!("write {}", path.display()))?;
    }
    if failures.is_empty() {
        println!("{}", dual_constraint::pass_note(&post)?);
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!("FAIL dual-constraint gate:");
        for failure in failures {
            eprintln!("  - {failure}");
        }
        Ok(ExitCode::from(1))
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::from(1)
        }
    }
}
