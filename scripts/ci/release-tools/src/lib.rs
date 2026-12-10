//! Release control commands independent of the inference workspace.

use anyhow::{Result, bail, ensure};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

pub mod assets;
pub mod baseline;
pub mod homebrew;
pub mod source;
pub mod statuses;
pub mod swift_package;

/// Validate immutable lowercase Git commit identities.
pub fn is_commit(value: &str) -> bool {
    is_lower_hex(value, 40)
}

/// Require exactly the given number of lowercase hexadecimal characters.
pub fn is_lower_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Validate a version tag without Docker-incompatible build metadata.
pub fn version_tag(tag: &str) -> Result<&str> {
    let version = tag
        .strip_prefix('v')
        .ok_or_else(|| anyhow::anyhow!("expected a release version tag"))?;
    let (core, suffix) = match version.split_once('-') {
        Some((core, suffix)) => (core, Some(suffix)),
        None => (version, None),
    };
    let numbers = core.split('.').collect::<Vec<_>>();
    ensure!(
        numbers.len() == 3 && numbers.iter().all(|part| valid_number(part)),
        "expected a release version tag"
    );
    if let Some(suffix) = suffix {
        for part in suffix.split('.') {
            ensure!(
                !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
                "invalid prerelease identifier"
            );
            if part.bytes().all(|b| b.is_ascii_digit()) && !valid_number(part) {
                bail!("invalid prerelease identifier");
            }
        }
    }
    Ok(version)
}

fn valid_number(part: &str) -> bool {
    !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_digit())
        && (part.len() == 1 || !part.starts_with('0'))
}

/// Append validated, single-line fields to the GitHub output file.
pub fn write_outputs(path: &Path, fields: &[(&str, &str)]) -> Result<()> {
    let mut content = String::new();
    for (key, value) in fields {
        ensure!(
            !key.contains(['\n', '\r', '=']) && !value.contains(['\n', '\r']),
            "invalid workflow output"
        );
        content.push_str(&format!("{key}={value}\n"));
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(content.as_bytes())?;
    Ok(())
}

/// Main executables share the same fail-closed exit behavior.
pub fn finish(result: Result<()>, prefix: &str) {
    if let Err(error) = result {
        eprintln!("{prefix}: {error:#}");
        std::process::exit(1);
    }
}
