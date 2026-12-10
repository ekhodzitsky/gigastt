//! Local-only, read-only build-cache inventory CLI.
use anyhow::{Result, ensure};
use clap::Parser;
use gigastt_cache_tools::{InventoryOptions, Limits, inventory, read_manifest, read_worktrees};
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

#[derive(Parser)]
#[command(about = "Read-only, explicitly scoped inventory of local Cargo build directories.")]
struct Cli {
    #[arg(long)]
    repo: PathBuf,
    #[arg(long)]
    manifest: PathBuf,
    /// Print private paths and receipt identities to local stdout only.
    #[arg(long)]
    local_details: bool,
    #[arg(long, default_value_t = 50_000)]
    max_entries: usize,
    #[arg(long, default_value_t = 1024)]
    max_processes: usize,
    #[arg(long, default_value_t = 256)]
    max_fds_per_process: usize,
}

fn run(args: Cli) -> Result<()> {
    ensure!(cfg!(target_os = "linux"), "Linux proc inventory required");
    let limits = Limits {
        max_entries: args.max_entries,
        max_processes: args.max_processes,
        max_fds_per_process: args.max_fds_per_process,
        ..Limits::default()
    };
    limits.validate()?;
    let manifest = read_manifest(&args.manifest)?;
    let worktrees = read_worktrees(&args.repo)?;
    let options = InventoryOptions {
        limits,
        local: args.local_details,
    };
    let report = inventory(&manifest, &worktrees, Path::new("/proc"), options)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => {
            // Never disclose paths or receipt identities even on malformed input.
            eprintln!(
                "Inventory could not be completed; check local manifest, repository and scan limits."
            );
            ExitCode::from(2)
        }
    }
}
