//! Hosted WER threshold CLI.

use anyhow::{Context, Result};
use gigastt_check_tools::{read_json, repository_root, wer};
use serde_json::Value;
use std::{env, fs, process::ExitCode};

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--self-test"] {
        return wer::self_test();
    }
    let input = args.first().context("JSON summary required")?;
    let root = repository_root();
    let threshold: f64 = fs::read_to_string(root.join(".github/wer-threshold.txt"))?
        .trim()
        .parse()?;
    let baseline = read_json(&root.join("crates/gigastt/tests/benchmark_baseline.json"))?;
    let data: Value = serde_json::from_str(input)?;
    let expected = baseline["sets"]["bundled"]["samples"]
        .as_u64()
        .context("missing bundled count")?;
    wer::check(&data, threshold, expected)?;
    println!(
        "PASS: WER={}% RTF={} RSS_load={}MB RSS_decode={}MB cold_start={}ms samples={}",
        data["wer"],
        data["rtf"],
        data["rss_after_load_mb"],
        data["rss_after_decode_mb"],
        data["cold_start_ms"],
        data["samples"]
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
