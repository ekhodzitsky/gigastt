//! Shared paths and byte-compatible JSON for benchmark reports.
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    fmt::Write as _,
    fs::{self, File},
    io,
    path::{Component, Path, PathBuf},
};

pub fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_reader(File::open(path).with_context(|| format!("open {}", path.display()))?)
        .with_context(|| format!("parse {}", path.display()))
}

/// Resolve existing path components, allowing a not-yet-created output path.
pub fn resolve_path(path: &Path) -> Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            _ => {
                resolved.push(component);
                match fs::symlink_metadata(&resolved) {
                    Ok(_) => resolved = resolved.canonicalize()?,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
    Ok(resolved)
}

/// Serialize report JSON with Python json.dumps' ASCII string escaping and indentation.
pub fn pretty_json(value: &Value) -> Result<String> {
    let raw = serde_json::to_string_pretty(value)?;
    let mut result = String::with_capacity(raw.len());
    for character in raw.chars() {
        if character < '\u{7f}' {
            result.push(character);
        } else {
            for unit in character.encode_utf16(&mut [0; 2]) {
                write!(result, "\\u{unit:04x}")?;
            }
        }
    }
    Ok(result)
}
