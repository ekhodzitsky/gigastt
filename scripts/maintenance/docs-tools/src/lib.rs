//! Documentation contract checks independent of inference builds.
use anyhow::{Context, Result};
use regex::Regex;
use std::{collections::BTreeSet, fs, path::Path};

pub mod allowlist;
pub mod cli;
pub mod links;
pub mod routes;
pub mod version;
pub mod wire;

type Strings = BTreeSet<String>;
type Failures = Vec<String>;

pub const CLI_DOC: &str = "docs/cli.md";
pub const API_DOC: &str = "docs/api.md";
pub const ASYNCAPI: &str = "docs/asyncapi.yaml";
pub const OPENAPI: &str = "docs/openapi.yaml";

/// Compiles an invariant, authored-in-source regular expression.
fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid static check pattern")
}

fn read(root: &Path, path: &str) -> Result<String> {
    fs::read_to_string(root.join(path)).with_context(|| format!("read {path}"))
}

fn captures_set(pattern: &Regex, text: &str) -> Strings {
    pattern
        .captures_iter(text)
        .map(|cap| cap[1].to_owned())
        .collect()
}

fn difference(left: &Strings, right: &Strings, exceptions: &Strings) -> Strings {
    left.difference(right)
        .filter(|item| !exceptions.contains(*item))
        .cloned()
        .collect()
}

/// Output of one documentation drift check.
pub struct Check {
    pub name: &'static str,
    pub failures: Failures,
}

impl Check {
    fn new(name: &'static str, failures: Failures) -> Self {
        Self { name, failures }
    }
}

/// Runs all ten gates before reporting any results. An unreadable source is fatal.
pub fn check_all(root: &Path) -> Result<Vec<Check>> {
    let allow =
        allowlist::load(&root.join("scripts/maintenance/docs-tools/check-docs-drift.allowlist"))?;
    let cli = cli::CliCheck::read(root)?;
    let mut results = cli_checks(&cli, &allow);
    results.extend(other_checks(root, &allow)?);
    Ok(results)
}

fn cli_checks(cli: &cli::CliCheck, allow: &allowlist::Allowlist) -> Vec<Check> {
    vec![
        Check::new(
            "CLI flags/envs (cli.md == CLI sources)",
            cli.check_flags(allow),
        ),
        Check::new(
            "CLI flag scoping (cli.md sections == clap structs)",
            cli.check_sections(allow),
        ),
        Check::new(
            "CLI defaults (cli.md [default: …] == clap)",
            cli.check_defaults(),
        ),
    ]
}

fn other_checks(root: &Path, allow: &allowlist::Allowlist) -> Result<Vec<Check>> {
    Ok(vec![
        Check::new(
            "WS error codes (asyncapi.yaml == api.md == ws/)",
            wire::check_ws(root, allow)?,
        ),
        Check::new(
            "audio formats (api.md/cli.md == audio.rs marker)",
            wire::check_formats(root)?,
        ),
        Check::new("relative links", links::check_links(root)?),
        Check::new(
            "OpenAPI paths + format claims",
            routes::check_openapi(root)?,
        ),
        Check::new(
            "no unconditional duration caps (all contract docs)",
            routes::check_duration(root)?,
        ),
        Check::new(
            ".github/SECURITY.md supported versions",
            version::check_security(root)?,
        ),
        Check::new(
            "crate version pins (README/architecture)",
            version::check_pins(root)?,
        ),
    ])
}
