//! Prove that only the two inert Cargo aliases differ from the full inventory.

mod inventory;
mod source;
mod workspace;

pub use inventory::{closure, compare_coverage, parse_command, tree_command, tree_rows};
pub use source::check_source;
pub use workspace::{Features, Manifests, check_tracked, inspect_workspace, workspace_manifests};

use anyhow::{Result, ensure};
use std::io::{self, Write};

pub const CORE: &str = "crates/gigastt-core/Cargo.toml";
pub const SERVER: &str = "crates/gigastt/Cargo.toml";
pub const ALIASES: [&str; 2] = ["unlace", "extended-aac"];

const fn matrix(exclude: &str) -> [&str; 8] {
    [
        "cargo",
        "hack",
        "check",
        "--feature-powerset",
        "--workspace",
        "--exclude-features",
        exclude,
        "--locked",
    ]
}

pub const ORIGINAL: &[&str] = &matrix("coreml,cuda,nnapi,ane");
pub const REDUCED: &[&str] = &matrix("coreml,cuda,nnapi,ane,unlace,extended-aac");

pub const WITNESSES: [(&str, &str, &str); 5] = [
    (CORE, "unlace", "file-decode"),
    (CORE, "extended-aac", "file-decode"),
    (
        CORE,
        "unlace,extended-aac,legacy-webm-opus",
        "legacy-webm-opus",
    ),
    (SERVER, "unlace,extended-aac", ""),
    (
        SERVER,
        "unlace,extended-aac,legacy-webm-opus",
        "legacy-webm-opus",
    ),
];

/// Keep explicit minimal checks alongside their full feature combinations.
pub const FEATURE_CHECKS: [(&str, &str); 4] = [
    (CORE, "candle"),
    (CORE, "__internals"),
    (CORE, "file-decode,ort-load-dynamic"),
    (SERVER, "candle"),
];

/// A minimal compile check for one manifest and feature selector.
fn check_command(manifest: &str, features: &str) -> Vec<String> {
    [
        "cargo",
        "check",
        "--locked",
        "--manifest-path",
        manifest,
        "--no-default-features",
        "--features",
        features,
    ]
    .iter()
    .map(|arg| (*arg).to_owned())
    .collect()
}

/// Compile alias labels and dedicated minimal profiles explicitly.
pub fn witness_commands() -> Vec<Vec<String>> {
    WITNESSES
        .iter()
        .map(|(manifest, aliases, _)| check_command(manifest, aliases))
        .chain(
            FEATURE_CHECKS
                .iter()
                .map(|(manifest, features)| check_command(manifest, features)),
        )
        .collect()
}

/// Native command inventory, never inferred from local feature names alone.
pub fn native_inventory(command: &[&str]) -> Result<Vec<String>> {
    let mut command = command.to_vec();
    command.push("--print-command-list");
    Ok(crate::output(&command)?
        .lines()
        .map(str::to_owned)
        .collect())
}

fn announce(message: &str) -> Result<()> {
    println!("{message}");
    io::stdout().flush()?;
    Ok(())
}

/// Every original feature combination must have an equivalent representative.
pub fn prove() -> Result<(Vec<String>, Vec<String>)> {
    announce(crate::output(&["cargo", "hack", "--version"])?.trim())?;
    let features = inspect_workspace()?;
    let (full, full_keys) = inventory::inventory(ORIGINAL, &features)?;
    let (reduced, reduced_keys) = inventory::inventory(REDUCED, &features)?;
    compare_coverage(&full_keys, &reduced_keys)?;
    ensure!(
        reduced.len() == reduced_keys.len(),
        "duplicate reduced effective class"
    );
    for (name, raw) in [("original", &full), ("reduced", &reduced)] {
        announce(&format!(
            "{name} inventory SHA-256: {}",
            crate::digest(raw.join("\n").as_bytes())
        ))?;
    }
    for (manifest, aliases, canonical_features) in WITNESSES {
        ensure!(
            inventory::tree(manifest, aliases)? == inventory::tree(manifest, canonical_features)?,
            "resolved dependency graph differs: {manifest} {aliases}"
        );
    }
    announce(&format!(
        "Verified native coverage: {} original and {} reduced commands; {} effective classes",
        full.len(),
        reduced.len(),
        full_keys.len()
    ))?;
    Ok((full, reduced))
}

/// Select full coverage if the narrow proof is unavailable. Never masks compiler failures.
pub fn run_complete() -> Result<()> {
    let result = prove();
    run_complete_with(result, crate::run)
}

/// Execute the selected matrix after proof completion; no compilation failure falls back.
pub fn run_complete_with(
    result: Result<(Vec<String>, Vec<String>)>,
    mut execute: impl FnMut(&[&str]) -> Result<()>,
) -> Result<()> {
    if let Err(error) = result {
        announce(&format!(
            "Alias proof unavailable ({error:#}); executing complete native matrix"
        ))?;
        return execute(ORIGINAL);
    }
    for witness in witness_commands() {
        execute(&witness.iter().map(String::as_str).collect::<Vec<_>>())?;
    }
    execute(REDUCED)
}
