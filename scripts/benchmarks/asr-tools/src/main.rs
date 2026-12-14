//! ASR gate CLI: compare immutable revisions, verify report, or provision pinned heads.

use anyhow::Result;
use clap::{ArgGroup, CommandFactory, Parser};
use gigastt_asr_tools::{Config, assets, measurement, quality, read_json, repository_root};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(group(ArgGroup::new("mode").args(["check","provision_models"])))]
struct Cli {
    #[arg(long)]
    check: Option<PathBuf>,
    #[arg(long)]
    provision_models: Option<PathBuf>,
    #[arg(long, required_unless_present_any = ["check", "provision_models"])]
    base: Option<String>,
    #[arg(long, default_value = "HEAD")]
    candidate: String,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    target_dir: Option<PathBuf>,
}

fn check_file(config: &Config, path: &std::path::Path) -> Result<()> {
    let mut report = read_json(path)?;
    let ratios = quality::check(config, &mut report)?;
    let applied = report
        .get("applied_text_reviews")
        .cloned()
        .unwrap_or_else(|| json!([]));
    println!(
        "{}",
        gigastt_asr_tools::pretty_json(&json!({"ratios":ratios,"applied_text_reviews":applied}))?
    );
    Ok(())
}

fn run() -> Result<()> {
    let args = Cli::parse();
    let config = Config::load(&repository_root()?)?;
    if let Some(cache) = args.provision_models {
        return assets::provision_models(&config, &cache);
    }
    if let Some(path) = args.check {
        return check_file(&config, &path);
    }
    let Some(base) = args.base.filter(|value| !value.is_empty()) else {
        Cli::command()
            .error(
                clap::error::ErrorKind::MissingRequiredArgument,
                "--base is required for measurement",
            )
            .exit();
    };
    let output = args
        .output
        .unwrap_or_else(|| config.root.join("target/asr-revisions"));
    let target_dir = args
        .target_dir
        .unwrap_or_else(|| config.root.join("target"));
    gigastt_revision_tools::install_cancellation()?;
    measurement::compare(
        &config,
        &measurement::Args {
            base,
            candidate: args.candidate,
            output,
            target_dir,
        },
    )
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ASR gate failed: {error:#}");
        std::process::exit(1);
    }
}
