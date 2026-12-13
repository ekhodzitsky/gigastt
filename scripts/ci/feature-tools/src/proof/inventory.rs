//! Parse the native inventory and close local feature graphs.

use super::{ALIASES, CORE, Features, SERVER};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    path::Path,
};

type Graph = BTreeMap<String, Vec<String>>;
pub type Coverage = BTreeSet<(String, BTreeSet<String>)>;
pub type Tree = Vec<(String, Vec<String>, bool)>;

/// Compute Cargo local-feature fixed point, retaining dependency activation edges.
pub fn closure(features: &Graph, selected: &BTreeSet<String>, is_core: bool) -> BTreeSet<String> {
    let mut pending: Vec<_> = selected.iter().cloned().collect();
    let mut seen = BTreeSet::new();
    while let Some(feature) = pending.pop() {
        if !seen.insert(feature.clone()) {
            continue;
        }
        if let Some(edges) = features.get(&feature) {
            pending.extend(edges.iter().cloned());
        }
    }
    for alias in ALIASES {
        seen.remove(alias);
        if !is_core {
            seen.remove(&format!("gigastt-core/{alias}"));
        }
    }
    seen
}

/// Accept only native Cargo commands and flags the proof knows how to normalize.
pub fn parse_command(line: &str, manifests: &Features) -> Result<(String, BTreeSet<String>)> {
    let args = crate::split_command(line)?;
    ensure!(
        matches!(args.len(), 5 | 6 | 8)
            && args[..4] == ["cargo", "check", "--locked", "--manifest-path"]
            && (args.len() == 5 || args[5] == "--no-default-features"),
        "unreviewed native command: {line}"
    );
    let manifest = &args[4];
    let graph = manifests
        .get(manifest)
        .with_context(|| format!("unknown manifest: {manifest}"))?;
    let selected = if args.len() == 8 {
        ensure!(args[6] == "--features", "unreviewed flags: {line}");
        let selectors: Vec<_> = args[7].split(',').collect();
        let selected: BTreeSet<_> = selectors.iter().map(|value| (*value).to_owned()).collect();
        ensure!(
            selected.len() == selectors.len() && !selected.contains(""),
            "empty feature: {line}"
        );
        selected
    } else if args.len() == 5 && graph.contains_key("default") {
        BTreeSet::from(["default".to_owned()])
    } else {
        BTreeSet::new()
    };
    Ok((manifest.clone(), selected))
}

/// Fail closed rather than accepting a reduced inventory with different semantics.
pub fn compare_coverage(full: &Coverage, reduced: &Coverage) -> Result<()> {
    ensure!(
        full == reduced,
        "native normalized feature inventories differ"
    );
    Ok(())
}

pub(super) fn inventory(command: &[&str], features: &Features) -> Result<(Vec<String>, Coverage)> {
    let raw = super::native_inventory(command)?;
    ensure!(
        !raw.is_empty() && raw.iter().collect::<BTreeSet<_>>().len() == raw.len(),
        "empty or duplicate native command inventory"
    );
    let mut coverage = BTreeSet::new();
    for line in &raw {
        let (manifest, selected) = parse_command(line, features)?;
        let graph = &features[&manifest];
        ensure!(
            selected.iter().all(|value| graph.contains_key(value)),
            "unknown feature in native command: {line}"
        );
        let closed = closure(graph, &selected, manifest == CORE);
        coverage.insert((manifest, closed));
    }
    Ok((raw, coverage))
}

/// Request plain Cargo tree output, even if CARGO_TERM_COLOR is forced.
pub fn tree_command<'a>(manifest: &'a str, selected: &'a str) -> Vec<&'a str> {
    let mut command = vec![
        "cargo",
        "tree",
        "--locked",
        "--manifest-path",
        manifest,
        "--no-default-features",
        "--color",
        "never",
        "--prefix",
        "depth",
        "--format",
        "{p}|{f}",
    ];
    if !selected.is_empty() {
        command.extend(["--features", selected]);
    }
    command
}

/// Normalize only the reviewed inert labels and preserve the duplicate subtree marker.
pub fn tree_rows(raw: &str, root: &Path) -> Result<Tree> {
    let mut rows = Vec::new();
    let suffixes = [CORE, SERVER].map(|manifest| {
        format!(
            " ({})",
            root.join(Path::new(manifest).parent().unwrap_or(Path::new("")))
                .display()
        )
    });
    for line in raw.lines() {
        let (package, features) = line
            .split_once('|')
            .with_context(|| format!("unreviewed Cargo tree row: {line}"))?;
        let mut labels: Vec<_> = features
            .strip_suffix(" (*)")
            .unwrap_or(features)
            .split(',')
            .filter(|value| !value.is_empty())
            .collect();
        if suffixes.iter().any(|suffix| package.ends_with(suffix)) {
            labels.retain(|label| !ALIASES.contains(label));
        }
        labels.sort();
        rows.push((
            package.to_owned(),
            labels.iter().map(|value| (*value).to_owned()).collect(),
            features.ends_with(" (*)"),
        ));
    }
    Ok(rows)
}

pub(super) fn tree(manifest: &str, selected: &str) -> Result<Tree> {
    tree_rows(
        &crate::output(&tree_command(manifest, selected))?,
        &env::current_dir()?,
    )
}
