//! Host-only benchmark tooling with no model or inference dependencies.
pub mod http;
pub mod server;
pub mod wav;

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// Locate fixture files relative to the installed repository source.
pub fn repo_root() -> Result<PathBuf> {
    let compiled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if compiled.join("crates/gigastt/tests/fixtures").is_dir() {
        return Ok(compiled.canonicalize()?);
    }
    let output = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    ensure!(output.status.success(), "run from the repository checkout");
    let root = PathBuf::from(String::from_utf8(output.stdout)?.trim());
    ensure!(
        root.join("crates/gigastt/tests/fixtures").is_dir(),
        "missing benchmark fixture directory"
    );
    Ok(root)
}

pub fn fixtures(root: &Path) -> Vec<PathBuf> {
    (0..5)
        .map(|i| root.join(format!("crates/gigastt/tests/fixtures/golos_{i:02}.wav")))
        .collect()
}

pub fn read_json(path: &Path) -> Result<Value> {
    let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(std::io::BufReader::new(file)).context("decode benchmark JSON")
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    create_parent(path)?;
    fs::write(path, format!("{}\n", serde_json::to_string_pretty(value)?))
        .with_context(|| format!("write {}", path.display()))
}

pub fn create_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Round measurement values only at the original protocol's reporting boundary.
pub fn round(value: f64, decimals: usize) -> f64 {
    // Formatting implements decimal ties-to-even directly, avoiding a second
    // rounding introduced by multiplying a binary float before rounding.
    format!("{value:.precision$}", precision = decimals)
        .parse::<f64>()
        .unwrap_or(value)
}

pub fn display(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(value) => {
            if *value {
                "True".into()
            } else {
                "False".into()
            }
        }
        Value::String(value) => value.clone(),
        Value::Number(number) if number.is_f64() => {
            let number = number.as_f64().unwrap_or_default();
            let text = format!("{number:?}");
            if let Some((base, exponent)) = text.split_once('e')
                && let Ok(power) = exponent.parse::<i32>()
            {
                return format!("{base}e{power:+03}");
            }
            text
        }
        value => value.to_string(),
    }
}

pub mod ttfp;

pub mod phrase;

pub mod opus_fixture;
