//! Keep the maintained tooling layout navigable.
use std::collections::{BTreeMap, BTreeSet};

const MAX_ENTRIES: usize = 20;

pub fn validate(paths: &[String]) -> Vec<String> {
    let mut entries: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for path in paths {
        let mut current = path.as_str();
        while let Some((dir, name)) = current.rsplit_once('/') {
            if matches!(dir.split('/').next(), Some("scripts" | "benchmark")) {
                entries.entry(dir).or_default().insert(name);
            }
            current = dir;
        }
    }
    let mut failures = Vec::new();
    for (dir, names) in entries {
        let count = names.len();
        if count > MAX_ENTRIES {
            failures.push(format!(
                "{dir} has {count} tracked entries (maximum {MAX_ENTRIES})"
            ));
        }
    }
    failures
}

#[cfg(test)]
mod tests;
