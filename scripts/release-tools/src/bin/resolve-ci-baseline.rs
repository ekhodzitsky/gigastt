//! Require an immutable, distinct ancestor for manual CI comparisons.
use clap::Parser;
use gigastt_release_tools::{baseline, finish};
use std::path::Path;

#[derive(Parser)]
struct Args {
    baseline_sha: String,
}

fn main() {
    let args = Args::parse();
    finish(
        baseline::resolve(&args.baseline_sha, Path::new(".")).map(|commit| println!("{commit}")),
        "Invalid CI baseline",
    );
}
