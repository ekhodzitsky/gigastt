//! Qualified hosted tokenizer comparison and exact receipt verification.
use anyhow::{Context, Result, ensure};
pub use gigastt_revision_tools::{ROLES, digest, git_bytes, git_command, sha, write_json};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[cfg(any(test, target_os = "linux"))]
mod capture;
#[cfg(target_os = "linux")]
pub mod driver;
pub mod identity;
pub mod measure;
#[cfg(any(target_os = "linux", test))]
mod oracle;
pub mod paired;
pub mod receipts;
pub mod resources;

pub const WRAPPER_SHA: &str = "001a473d2076ea34b96cf83abe226033a460c00e8967dd265809aaeb3f4fea7a";
pub const BENCH_SHA: &str = "5d2fcef9010614f0f8c6d627e9e2e2005f4423daffc1d87c85b25286e109274c";
pub const MANIFEST: &str = "crates/gigastt-core/Cargo.toml";
pub const TOKENIZER: &str = "crates/gigastt-core/src/inference/tokenizer.rs";
pub const BENCH: &str = "crates/gigastt-core/benches/tokenizer.rs";
pub const EXAMPLE: &str = "crates/gigastt-core/examples/tokenizer_crossover.rs";
pub const OVERLAY: &[u8] = b"\n[[example]]\nname = \"tokenizer_crossover\"\ncrate-type = [\"cdylib\"]\nrequired-features = [\"__internals\"]\n";
pub const EXPECTED_STATUS: &[u8] =
    b" M crates/gigastt-core/Cargo.toml\0?? crates/gigastt-core/examples/tokenizer_crossover.rs\0";

/// Source checkout containing the qualified wrapper, not a measured worktree.
pub fn repository_root() -> Result<PathBuf> {
    gigastt_revision_tools::repository_root().context("missing tool checkout root")
}

pub fn wrapper(root: &Path) -> Result<Vec<u8>> {
    let bytes = fs::read(root.join("scripts/benchmarks/tokenizer-tools/tokenizer_wrapper.rs"))?;
    ensure!(
        digest(&bytes) == WRAPPER_SHA,
        "tokenizer wrapper differs from qualification"
    );
    Ok(bytes)
}

pub fn json_file(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| format!("parsing {}", path.display()))
}

pub fn json_lines(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    text.lines()
        .map(|line| {
            serde_json::from_str(line).with_context(|| format!("parsing {}", path.display()))
        })
        .collect()
}

pub fn command(args: &[&str]) -> Result<String> {
    let (program, args) = args.split_first().context("no command")?;
    let output = Command::new(program).args(args).output()?;
    ensure!(
        output.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

pub fn exact_object(value: &Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|map| map.len() == keys.len() && keys.iter().all(|key| map.contains_key(*key)))
}

pub fn string<'a>(value: &'a Value, label: &str) -> Result<&'a str> {
    value.as_str().with_context(|| format!("invalid {label}"))
}

pub fn array<'a>(value: &'a Value, label: &str) -> Result<&'a [Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .with_context(|| format!("invalid {label}"))
}

pub fn positive_digits(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('0') && value.bytes().all(|b| b.is_ascii_digit())
}

pub fn absolute(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return Ok(path.canonicalize()?);
    }
    let parent = path.parent().context("missing path parent")?;
    let name = path.file_name().context("missing path name")?;
    Ok(absolute(parent)?.join(name))
}

#[cfg(test)]
mod tests;
