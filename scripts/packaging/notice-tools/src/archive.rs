//! Verify complete notice membership without extracting a ZIP archive.

use crate::verified_payloads;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};
use zip::{ZipReadOptions, read::Config, unstable::read::ZipIterable};

fn member_name(prefix: &str, relative: &str) -> String {
    // ZIP member names use POSIX separators even on Windows.
    let prefix_parts = prefix.split('/').filter(|part| !matches!(*part, "" | "."));
    let prefix_parts = prefix_parts.collect::<Vec<_>>().join("/");
    let absolute = if prefix.starts_with("//") && !prefix.starts_with("///") {
        "//"
    } else if prefix.starts_with('/') {
        "/"
    } else {
        ""
    };
    if prefix_parts.is_empty() {
        format!("{absolute}{relative}")
    } else {
        format!("{absolute}{prefix_parts}/{relative}")
    }
}

/// Verify exactly one occurrence of each expected notice under an optional POSIX prefix.
pub fn check_archive(root: &Path, path: &Path, prefix: &str) -> Result<()> {
    let mut expected = BTreeMap::new();
    for notice in verified_payloads(root)? {
        expected.insert(member_name(prefix, &notice.relative), notice.data);
    }
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut archive =
        ZipIterable::try_new(file, Config::default())?.enforce_header_consistency(true);
    let entries = archive.files()?;
    let mut seen = BTreeMap::new();
    while let Some(entry) = entries.next() {
        let entry = entry?;
        let name = entry.name()?.into_owned();
        if let Some(data) = expected.get(&name) {
            ensure!(
                seen.insert(name.clone(), ()).is_none(),
                "Missing, duplicate or damaged decoder notice: {name}"
            );
            let mut file = entry.with_reader(entries.reader_mut(), ZipReadOptions::default())?;
            verify_member(&mut file, data, &name)?;
        }
    }
    for name in expected.keys() {
        ensure!(
            seen.contains_key(name),
            "Missing, duplicate or damaged decoder notice: {name}"
        );
    }
    Ok(())
}

fn verify_member(file: &mut impl Read, expected: &[u8], name: &str) -> Result<()> {
    let mut data = Vec::new();
    // Known notice sizes bound decompression even if a member contains unexpected bytes.
    file.take(expected.len() as u64 + 1)
        .read_to_end(&mut data)
        .with_context(|| format!("read decoder notice: {name}"))?;
    ensure!(
        data == expected,
        "Missing, duplicate or damaged decoder notice: {name}"
    );
    Ok(())
}
