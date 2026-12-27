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

use anyhow::Result;
pub use gigastt_tool_support::file_digest as binary_hash;
use gigastt_tool_support::report::pretty_json;
pub use gigastt_tool_support::report::{read_json, resolve_path};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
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

fn mkdir_new(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path)?;
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut ascii = pretty_json(value)?;
    ascii.push('\n');
    fs::write(path, ascii)?;
    Ok(())
}
