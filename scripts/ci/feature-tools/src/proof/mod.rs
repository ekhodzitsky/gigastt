//! Coverage proof for the two reviewed, inert Cargo alias feature labels.

mod inventory;
mod source;
mod workspace;

pub use inventory::{closure, compare_coverage, parse_command, tree_command, tree_rows};
pub use source::check_source;
pub use workspace::{Features, Manifests, inspect_workspace, workspace_manifests};

use anyhow::{Result, ensure};
use std::io::{self, Write};

pub const CORE: &str = "crates/gigastt-core/Cargo.toml";
pub const SERVER: &str = "crates/gigastt/Cargo.toml";
pub const ALIASES: [&str; 2] = ["unlace", "extended-aac"];

pub const ORIGINAL: &[&str] = &[
    "cargo",
    "hack",
    "check",
    "--feature-powerset",
    "--workspace",
    "--exclude-features",
    "coreml,cuda,nnapi,ane",
    "--locked",
];
pub const REDUCED: &[&str] = &[
    "cargo",
    "hack",
    "check",
    "--feature-powerset",
    "--workspace",
    "--exclude-features",
    "coreml,cuda,nnapi,ane,unlace,extended-aac",
    "--locked",
];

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

/// Independently cover each of the old aliases, even after deduplicating the inventory.
pub fn witness_commands() -> Vec<Vec<String>> {
    WITNESSES
        .iter()
        .map(|(manifest, aliases, _)| {
            [
                "cargo",
                "check",
                "--locked",
                "--manifest-path",
                manifest,
                "--no-default-features",
                "--features",
                aliases,
            ]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect()
        })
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

/// Return original and reduced native inventories only after establishing equivalence.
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
    for (manifest, aliases, canonical) in WITNESSES {
        ensure!(
            inventory::tree(manifest, aliases)? == inventory::tree(manifest, canonical)?,
            "resolved dependency graph differs: {manifest} {aliases}"
        );
    }
    announce(&format!(
        "Verified native coverage: {} original commands -> {} reduced commands; {} effective classes",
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
