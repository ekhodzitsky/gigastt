//! Report actual manual job outcomes through GitHub's commit-status API.
use anyhow::Result;
use clap::Parser;
use gigastt_release_tools::{
    finish,
    statuses::{self, Workflow},
};

#[derive(Parser)]
struct Args {
    #[arg(value_parser = ["ci", "ci-quick", "ci-model", "publication"])]
    group: String,
    #[arg(long)]
    start: bool,
}

fn run(args: Args) -> Result<()> {
    let workflow = Workflow::from_env()?;
    let needs = if args.start {
        None
    } else {
        Some(serde_json::from_str(&std::env::var("JOB_RESULTS")?)?)
    };
    for (context, state) in statuses::updates(&args.group, needs.as_ref())? {
        workflow.report(context, state)?;
    }
    Ok(())
}

fn main() {
    finish(run(Args::parse()), "Manual status reporting failed");
}
