//! Update the Swift binary-target URL and checksum after verified publication.
use crate::is_lower_hex;
use anyhow::{Result, ensure};
use regex::{Captures, Regex};
use std::{fs, path::Path};

fn replace_field(source: &str, field: &str, value: &str) -> Result<String> {
    let pattern = Regex::new(&format!(r#"(?m)^([ \t]*{field}:\s*")[^"]*(")"#))?;
    ensure!(
        pattern.find_iter(source).count() == 1,
        "expected exactly one {field} substitution"
    );
    Ok(pattern
        .replace(source, |captures: &Captures<'_>| {
            format!("{}{value}{}", &captures[1], &captures[2])
        })
        .into_owned())
}

pub fn rewrite(source: &str, url: &str, checksum: &str) -> Result<String> {
    ensure!(
        url.starts_with("https://")
            && !url.contains(['"', '\\', '\r', '\n'])
            && !url.chars().any(char::is_control),
        "invalid release asset URL"
    );
    ensure!(is_lower_hex(checksum, 64), "invalid SHA-256 checksum");
    let updated = replace_field(source, "url", url)?;
    replace_field(&updated, "checksum", checksum)
}

pub fn update(path: &Path, url: &str, checksum: &str) -> Result<()> {
    let source = fs::read_to_string(path)?;
    let updated = rewrite(&source, url, checksum)?;
    fs::write(path, updated)?;
    Ok(())
}

#[cfg(test)]
mod tests;
