//! Keep the maintained tooling layout navigable.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

const MAX_ENTRIES: usize = 20;

pub fn validate(paths: &[String]) -> Vec<String> {
    let mut entries: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for path in paths {
        if !path.starts_with("scripts/") && !path.starts_with("benchmark/") {
            continue;
        }
        let mut parent = PathBuf::new();
        for component in path.split('/') {
            if parent.starts_with("scripts") || parent.starts_with("benchmark") {
                entries
                    .entry(parent.clone())
                    .or_default()
                    .insert(component.to_owned());
            }
            parent.push(component);
        }
    }
    entries
        .into_iter()
        .filter(|(_, entries)| entries.len() > MAX_ENTRIES)
        .map(|(directory, entries)| {
            format!(
                "{} has {} tracked entries (maximum {MAX_ENTRIES})",
                directory.display(),
                entries.len()
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
