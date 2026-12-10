//! Opt-in physical paired Criterion experiment; never a replacement for the real gate.

mod diagnostics;
mod measure;
mod platform;
mod provenance;
mod schedule;

pub use diagnostics::{assess, summarize};
pub use measure::{measure, read_measurement};
pub use provenance::{Artifact, Binaries, validated_binaries};
pub use schedule::{run, run_with};

use anyhow::{Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fmt::Write as _,
    fs::{self, File},
    io::{self, Read},
    path::{Component, Path, PathBuf},
};

pub const CASES: [(&str, [&str; 2]); 2] = [
    (
        "tokenizer",
        [
            "tokenizer_decode/decode_64_ids",
            "tokenizer_decode/decode_1024_ids",
        ],
    ),
    (
        "decode",
        [
            "decode_audio/pcm16_wav_3s",
            "decode_telephony_raw/raw_pcmu_8k",
        ],
    ),
];
pub const PAIR_COUNT: usize = 7;
pub const LIMIT: f64 = 0.05;

pub fn repository_root() -> Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?)
}

pub fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_reader(File::open(path).with_context(|| format!("open {}", path.display()))?)
        .with_context(|| format!("parse {}", path.display()))
}

/// Stream the exact executable SHA-256 before and after the complete physical pilot.
pub fn binary_hash(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    let mut output = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(output, "{byte:02x}")?;
    }
    Ok(output)
}

pub fn resolve_path(path: &Path) -> Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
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

fn mkdir_new(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path)?;
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let json = serde_json::to_string_pretty(value)?;
    let mut ascii = String::new();
    for character in json.chars() {
        if character < '\u{7f}' {
            ascii.push(character);
        } else {
            for unit in character.encode_utf16(&mut [0; 2]) {
                write!(ascii, "\\u{unit:04x}")?;
            }
        }
    }
    ascii.push('\n');
    fs::write(path, ascii)?;
    Ok(())
}
