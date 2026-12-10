//! Hash the runner-extracted cache action, including bounded regular-file metadata.

use crate::{
    ProofError, Result,
    commands::{digest, file_digest, python_json},
    require,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

struct Inventory {
    entries: BTreeMap<String, Value>,
    total: u64,
}

impl Inventory {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            total: 0,
        }
    }

    fn walk(&mut self, path: &Path, root: &Path) -> Result<()> {
        for child in fs::read_dir(path)? {
            let child = child?.path();
            let relative = child
                .strip_prefix(root)
                .map_err(|_| ProofError::Unavailable("ValueError"))?
                .to_str()
                .ok_or(ProofError::Unavailable("ValueError"))?
                .to_owned();
            require(
                self.entries.len() < 256 && relative.len() < 512,
                "cache action source inventory exceeds bound",
            )?;
            let info = fs::symlink_metadata(&child)?;
            let mode = mode(&info)?;
            if info.is_dir() {
                self.entries
                    .insert(relative.clone(), json!([relative, "dir", mode]));
                self.walk(&child, root)?;
                continue;
            }
            self.add_file(&child, &info, relative)?;
        }
        Ok(())
    }
    fn add_file(&mut self, path: &Path, info: &fs::Metadata, relative: String) -> Result<()> {
        require(info.is_file(), "unreviewed cache action source member")?;
        self.total = self
            .total
            .checked_add(info.len())
            .ok_or(ProofError::Unavailable("ValueError"))?;
        require(
            self.total <= 32 * 1024 * 1024,
            "cache action source exceeds byte bound",
        )?;
        let hashed = file_digest(path)?;
        require(
            same_metadata(info, &fs::symlink_metadata(path)?)?,
            "cache action source changed during inspection",
        )?;
        self.entries.insert(
            relative.clone(),
            json!([relative, "file", mode(info)?, info.len(), hashed]),
        );
        Ok(())
    }
}

#[cfg(unix)]
fn mode(info: &fs::Metadata) -> Result<u32> {
    use std::os::unix::fs::MetadataExt;
    Ok(info.mode() & 0o7777)
}

#[cfg(not(unix))]
fn mode(_: &fs::Metadata) -> Result<u32> {
    Err(ProofError::Unavailable("OSError"))
}

#[cfg(unix)]
fn same_metadata(old: &fs::Metadata, new: &fs::Metadata) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    Ok((
        old.ino(),
        old.size(),
        old.mode(),
        old.mtime(),
        old.mtime_nsec(),
    ) == (
        new.ino(),
        new.size(),
        new.mode(),
        new.mtime(),
        new.mtime_nsec(),
    ))
}

#[cfg(not(unix))]
fn same_metadata(_: &fs::Metadata, _: &fs::Metadata) -> Result<bool> {
    Err(ProofError::Unavailable("OSError"))
}

/// Validate the runner's actual extracted source, not the moving action tag.
pub fn cache_action_identity(workspace: &Path, temp: &Path) -> Result<String> {
    let workspace = workspace.canonicalize()?;
    let temp = temp.canonicalize()?;
    require(
        temp.file_name().is_some_and(|name| name == "_temp")
            && workspace.parent().and_then(Path::parent) == temp.parent(),
        "unreviewed runner action layout",
    )?;
    let source = temp
        .parent()
        .ok_or_else(crate::missing)?
        .join("_actions/Swatinem/rust-cache/v2");
    require(
        source.is_dir() && source.canonicalize()? == source && source.join("action.yml").is_file(),
        "cache action source unavailable",
    )?;
    let mut inventory = Inventory::new();
    inventory.walk(&source, &source)?;
    require(!inventory.entries.is_empty(), "empty cache action source")?;
    let records: Vec<_> = inventory.entries.into_values().collect();
    Ok(digest(python_json(&json!(records), true)?.as_bytes()))
}
