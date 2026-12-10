//! Generate a validated, byte-identical external initializer inventory.
use crate::digest;
use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Copy)]
pub struct Profile {
    pub count: usize,
    pub bytes: u64,
    pub sha256: &'static str,
    pub prefix: &'static str,
    pub newline: bool,
}

pub const FILE: Profile = Profile {
    count: 501,
    bytes: 3091081728,
    sha256: "ce090f6ebd654dfe4108c6bf196b6bb80f3fc44994d217381119e1e9757566b6",
    prefix: "multilingual_v2_rnnt_encoder_",
    newline: false,
};
pub const STREAM: Profile = Profile {
    count: 532,
    bytes: 3082549248,
    sha256: "ffe9d78fa59c6334719e7581ed6bf4bee2d0c567b3ab72ef23a48723c6a75a3c",
    prefix: "multilingual_v2_rnnt_dynamic_stream_step_",
    newline: true,
};

#[derive(Serialize)]
struct Entry {
    bytes: u64,
    sha256: String,
}

fn matches(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix).is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    })
}

fn file_sizes(directory: &Path, profile: Profile) -> Result<BTreeMap<String, u64>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !matches(&name, profile.prefix) {
            continue;
        }
        let meta = fs::symlink_metadata(entry.path())?;
        ensure!(
            meta.is_file() && meta.len() > 0,
            "initializer is not a nonempty regular file: {name}"
        );
        files.insert(name, meta.len());
    }
    ensure!(
        files.len() == profile.count,
        "expected {} qualified initializer files",
        profile.count
    );
    ensure!(
        files.values().sum::<u64>() == profile.bytes,
        "initializer total size is not qualified"
    );
    Ok(files)
}

pub fn inventory(directory: &Path, profile: Profile) -> Result<Vec<u8>> {
    let mut entries = BTreeMap::new();
    for (name, bytes) in file_sizes(directory, profile)? {
        let sha256 = digest(&directory.join(&name))?;
        entries.insert(name, Entry { bytes, sha256 });
    }
    let mut encoded = serde_json::to_vec(&entries)?;
    if profile.newline {
        encoded.push(b'\n');
    }
    ensure!(
        crate::hex(&Sha256::digest(&encoded)) == profile.sha256,
        "initializer inventory does not match the qualified export"
    );
    Ok(encoded)
}

#[cfg(test)]
mod tests;
