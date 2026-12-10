//! Validate and rewrite release checksum pins without changing non-pin content.
use anyhow::{Result, ensure};
use regex::Regex;
use std::collections::BTreeMap;

pub const TARGETS: [&str; 3] = [
    "aarch64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
];

fn checksum(sums: &str, asset: &str) -> Result<String> {
    let mut matches = Vec::new();
    for line in sums.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields
            .last()
            .is_some_and(|name| name.trim_start_matches('*') == asset)
        {
            matches.push(fields);
        }
    }
    ensure!(
        matches.len() == 1 && matches[0].len() == 2,
        "Expected exactly one valid SHA256 for {asset}"
    );
    let hash = matches[0][0];
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "Expected exactly one valid SHA256 for {asset}"
    );
    Ok(hash.to_ascii_lowercase())
}

/// Rewrite all exact pins only after validating every release checksum.
pub fn rewrite(formula: &str, tag: &str, sums: &str) -> Result<String> {
    let version = crate::version_tag(tag)?;
    let mut checksums = BTreeMap::new();
    for target in TARGETS {
        checksums.insert(
            target,
            checksum(sums, &format!("gigastt-{version}-{target}.tar.gz"))?,
        );
    }
    let pattern = Regex::new(r#"(?m)^  version "[^"]+"$"#)?;
    ensure!(
        pattern.find_iter(formula).count() == 1,
        "Expected exactly one formula version"
    );
    let mut updated = pattern
        .replace(formula, format!("  version \"{version}\"").as_str())
        .into_owned();
    for (target, hash) in checksums {
        updated = replace_pin(&updated, tag, target, &hash)?;
    }
    Ok(updated)
}

fn replace_pin(formula: &str, tag: &str, target: &str, checksum: &str) -> Result<String> {
    let version = crate::version_tag(tag)?;
    let pattern = Regex::new(&format!(
        r#"(url "https://github\.com/ekhodzitsky/gigastt/releases/download/)[^/]+/gigastt-[^/"\s]+-{}\.tar\.gz"(\s+)sha256 "[0-9a-fA-F]{{64}}""#,
        regex::escape(target)
    ))?;
    ensure!(
        pattern.find_iter(formula).count() == 1,
        "Expected exactly one formula pin for {target}"
    );
    let result = pattern.replace(formula, |captures: &regex::Captures<'_>| {
        format!(
            "{}{tag}/gigastt-{version}-{target}.tar.gz\"{}sha256 \"{checksum}\"",
            &captures[1], &captures[2]
        )
    });
    Ok(result.into_owned())
}
