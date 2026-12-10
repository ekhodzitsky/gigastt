//! Command-line entry point for model release baseline validation.

use anyhow::Result;
use gigastt_check_tools::{model_baseline, read_json, repository_root};
use std::fs;

fn main() -> Result<()> {
    let root = repository_root();
    let recipe = read_json(&root.join("benchmark/model-release.json"))?;
    let source = fs::read_to_string(root.join("crates/gigastt-core/src/model/variant.rs"))?;
    model_baseline::check(&recipe, &source)?;
    println!("Model release baseline matches the current runtime bundle");
    Ok(())
}
