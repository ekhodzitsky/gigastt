//! Parse named documentation exceptions, requiring justification for every entry.
use crate::{Strings, regex};
use anyhow::{Context, Result, bail};
use std::{collections::BTreeMap, fs, path::Path};

pub type Allowlist = BTreeMap<String, BTreeMap<String, String>>;

/// Loads the optional checked-in allowlist. Every exception needs a reason.
pub fn load(path: &Path) -> Result<Allowlist> {
    if !path.exists() {
        return Ok(Allowlist::new());
    }
    let source = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    parse(&source, path)
}

fn parse(source: &str, path: &Path) -> Result<Allowlist> {
    let mut sections = Allowlist::new();
    let header = regex(r"^\[([a-z0-9-]+)\]$");
    let mut current = None;
    for (index, raw) in source.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(cap) = header.captures(line) {
            current = Some(cap[1].to_owned());
            sections.entry(cap[1].to_owned()).or_default();
            continue;
        }
        let Some(current) = &current else {
            bail!(
                "{}:{}: entry outside a [section]: {line:?}",
                path.display(),
                index + 1
            );
        };
        let (value, reason) = parse_entry(line).with_context(|| {
            format!(
                "{}:{}: allowlist entry lacks a justification: {line:?}",
                path.display(),
                index + 1
            )
        })?;
        sections
            .entry(current.to_owned())
            .or_default()
            .insert(value.trim().to_owned(), reason.trim().to_owned());
    }
    Ok(sections)
}

pub(crate) fn exceptions(allow: &Allowlist, section: &str) -> Strings {
    allow
        .get(section)
        .map(|entries| entries.keys().cloned().collect())
        .unwrap_or_default()
}

fn parse_entry(line: &str) -> Result<(&str, &str)> {
    let Some((value, reason)) = line.split_once('#') else {
        bail!("missing reason");
    };
    if reason.trim().is_empty() {
        bail!("empty reason");
    }
    Ok((value, reason))
}
