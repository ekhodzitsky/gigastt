//! Require an explicit inventory decision for every maintained Python source.
use std::collections::{BTreeMap, BTreeSet};

fn retained_family(family: &str) -> bool {
    matches!(
        family,
        "research-ml"
            | "research-data"
            | "research-analysis"
            | "cross-asr"
            | "historical"
            | "language-smoke"
    )
}

fn parse_inventory(source: &str) -> Result<BTreeMap<String, String>, String> {
    let mut entries = BTreeMap::new();
    for (index, line) in source.lines().enumerate().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        let [original, path, _, decision, family, reason, ..] = fields.as_slice() else {
            return Err(format!("invalid Python inventory row {}", index + 1));
        };
        if reason.trim().is_empty() || *reason == "-" {
            return Err(format!("missing Python justification for {original}"));
        }
        if *decision == "migrated" {
            if *path != "-" {
                return Err(format!(
                    "migrated Python source still lists a live path: {original}"
                ));
            }
            continue;
        }
        let valid = match *decision {
            "retain" => retained_family(family) && !path.starts_with("scripts/"),
            "rust-migration-required" => original == path,
            _ => false,
        };
        if !valid || !path.ends_with(".py") {
            return Err(format!("invalid Python scope decision for {path}"));
        }
        if entries
            .insert(path.to_string(), decision.to_string())
            .is_some()
        {
            return Err(format!("duplicate Python inventory path: {path}"));
        }
    }
    Ok(entries)
}

pub fn validate(inventory: &str, paths: impl IntoIterator<Item = String>) -> Vec<String> {
    let entries = match parse_inventory(inventory) {
        Ok(entries) => entries,
        Err(error) => return vec![error],
    };
    let current: BTreeSet<_> = paths
        .into_iter()
        .filter(|path| path.ends_with(".py"))
        .collect();
    let expected: BTreeSet<_> = entries.into_keys().collect();
    let mut failures = Vec::new();
    for path in current.difference(&expected) {
        failures.push(format!("unreviewed Python source: {path}"));
    }
    for path in expected.difference(&current) {
        failures.push(format!("stale Python inventory path: {path}"));
    }
    failures
}

#[cfg(test)]
mod tests;
