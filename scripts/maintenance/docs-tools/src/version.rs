//! Check supported workspace versions and embedded dependency pins.
use crate::{Failures, read, regex};
use anyhow::{Result, bail};
use std::path::Path;

const SECURITY: &str = ".github/SECURITY.md";
const PINS: &[&str] = &["README.md", "docs/architecture.md"];

fn workspace_version(root: &Path) -> Result<(u64, u64)> {
    let text = read(root, "Cargo.toml")?;
    let pattern = regex(r#"(?m)^version\s*=\s*"(\d+)\.(\d+)\.(\d+)""#);
    let Some(cap) = pattern.captures(&text) else {
        bail!("Cargo.toml: workspace version not found");
    };
    Ok((cap[1].parse()?, cap[2].parse()?))
}

/// Check the current and previous minor support table.
pub fn check_security(root: &Path) -> Result<Failures> {
    if !root.join(SECURITY).exists() {
        return Ok(vec![".github/SECURITY.md missing".to_owned()]);
    }
    let (major, minor) = workspace_version(root)?;
    let current = format!("{major}.{minor}.x");
    let text = read(root, SECURITY)?;
    let mut failures = Vec::new();
    if !table_contains(&text, &current, "current") {
        failures.push(format!(".github/SECURITY.md: supported-versions table must mark `{current}` as Yes (current) (workspace version is {major}.{minor}.*)"));
    }
    if minor > 0 {
        let previous = format!("{major}.{}.x", minor - 1);
        if !table_contains(&text, &previous, "previous") {
            failures.push(format!(".github/SECURITY.md: supported-versions table must mark `{previous}` as Yes (previous) (workspace minor is {major}.{minor})"));
        }
    }
    Ok(failures)
}

fn table_contains(text: &str, version: &str, status: &str) -> bool {
    regex(&format!(
        r"\|\s*{}\s*\|\s*Yes\s*\({status}\)",
        regex::escape(version)
    ))
    .is_match(text)
}

/// Check the README and reference architecture pin against the workspace minor.
pub fn check_pins(root: &Path) -> Result<Failures> {
    let (major, minor) = workspace_version(root)?;
    let expected = format!("{major}.{minor}");
    let pattern = regex(r#"gigastt-core\s*=\s*"(\d+)\.(\d+)(?:\.\d+)?""#);
    let mut failures = Vec::new();
    for path in PINS {
        if !root.join(path).exists() {
            failures.push(format!("{path}: missing"));
            continue;
        }
        let text = read(root, path)?;
        if !pattern.is_match(&text) {
            failures.push(format!(
                "{path}: expected a `gigastt-core = \"{expected}\"` pin"
            ));
        }
        for cap in pattern.captures_iter(&text) {
            if cap[1].parse::<u64>()? != major || cap[2].parse::<u64>()? != minor {
                failures.push(format!("{path}: pin gigastt-core = \"{}.{}\" does not match workspace {expected} (use gigastt-core = \"{expected}\")", &cap[1], &cap[2]));
            }
        }
    }
    Ok(failures)
}
