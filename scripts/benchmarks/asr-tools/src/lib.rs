//! Paired Linux CPU ASR comparison with exact pinned inputs and immutable source revisions.

pub mod affinity;
pub mod assets;
pub mod build;
pub mod commands;
pub mod measurement;
pub mod quality;
pub mod wav;

use anyhow::{Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fmt::Write as _,
    fs::{self, File},
    io::{self, Read},
    path::{Component, Path, PathBuf},
};

pub const HEADS: [&str; 2] = ["rnnt", "e2e_rnnt"];
pub const CASES: [&str; 4] = ["golos_00.wav", "golos_01.wav", "golos_02.wav", "long.wav"];
pub const SIDES: [&str; 2] = ["base", "candidate"];
pub const TEST: &str = "test_asr_revision_probe";
pub const PROBE: &str = "crates/gigastt-core/tests/asr_revision_probe.rs";
pub const ROUNDS: usize = 7;

/// The request determines coverage independently of the untrusted report.
pub(crate) fn measured_heads(selected: Option<&str>) -> Result<&'static [&'static str]> {
    let Some(name) = selected else {
        return Ok(&HEADS);
    };
    let index = HEADS
        .iter()
        .position(|&head| head == name)
        .context("unknown ASR head")?;
    Ok(&HEADS[index..=index])
}

pub struct Config {
    pub root: PathBuf,
    pub assets: Value,
    pub assets_file: PathBuf,
    pub review_file: PathBuf,
}

impl Config {
    pub fn load(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let assets_file = root.join("scripts/benchmarks/asr-tools/asr-performance-assets.json");
        let review_file = root.join("scripts/benchmarks/asr-tools/asr-reviewed-text.json");
        let assets = read_json(&assets_file)?;
        Ok(Self {
            root,
            assets,
            assets_file,
            review_file,
        })
    }
}

pub fn repository_root() -> Result<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .context("locate ASR source repository")
}

pub fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_reader(File::open(path).with_context(|| format!("open {}", path.display()))?)
        .with_context(|| format!("parse {}", path.display()))
}

/// SHA-256 streaming verification, never holding model files in memory.
pub fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hex(&hash.finalize()))
}

pub fn hex(bytes: &[u8]) -> String {
    let mut value = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut value, "{byte:02x}");
    }
    value
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub fn hex_sha(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value
        .get(key)
        .with_context(|| format!("missing/invalid ASR evidence: {key}"))
}

pub fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    field(value, key)?
        .as_str()
        .with_context(|| format!("missing/invalid ASR evidence: {key}"))
}

pub fn object(value: &Value) -> Result<&serde_json::Map<String, Value>> {
    value.as_object().context("missing/invalid ASR object")
}

pub fn integer(value: &Value) -> Result<u64> {
    value.as_u64().context("missing/invalid ASR integer")
}

pub fn exactly_keys(value: &Value, keys: &[&str]) -> bool {
    value.as_object().is_some_and(|members| {
        members.len() == keys.len() && keys.iter().all(|key| members.contains_key(*key))
    })
}

/// Resolve existing path components, allowing a not-yet-created output path.
pub fn resolve_path(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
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
