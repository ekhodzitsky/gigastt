//! Canonical receipt encoding and exact shape validation.

use super::PARTITIONS;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fmt::{Display, Formatter, Write},
};

const MAX_RECEIPT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    pub head: String,
    pub tree: String,
    pub repo_id: u64,
    pub run: u64,
    pub attempt: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Toolchain {
    pub rustc: String,
    pub cargo: String,
    pub hack: String,
    pub hack_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub count: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Original,
    Reduced,
}

impl Display for Mode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Original => f.write_str("original"),
            Self::Reduced => f.write_str("reduced"),
        }
    }
}

pub type Command = Vec<String>;
pub type Row = (usize, Command);
pub type Plan = Vec<(Command, String)>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub scope: Scope,
    pub partition: u32,
    pub mode: Mode,
    pub toolchain: Toolchain,
    pub inventory: Identity,
    pub rows: Vec<Row>,
    pub witnesses: Vec<Command>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aggregate {
    pub count: usize,
    pub sha256: String,
    pub mode: Mode,
    pub witnesses: usize,
    pub scope: Scope,
    pub receipt_sha256: BTreeMap<u32, String>,
}

/// Preserve Python's sorted compact JSON, ASCII escapes and trailing newline.
pub fn encode(value: &impl Serialize) -> Result<Vec<u8>> {
    let mut sorted = serde_json::to_value(value)?;
    sorted.sort_all_objects();
    let text = serde_json::to_string(&sorted)?;
    let mut ascii = String::with_capacity(text.len() + 1);
    for character in text.chars() {
        if character < '\u{7f}' {
            ascii.push(character);
        } else {
            for unit in character.encode_utf16(&mut [0; 2]) {
                write!(ascii, "\\u{unit:04x}")?;
            }
        }
    }
    ascii.push('\n');
    Ok(ascii.into_bytes())
}

/// Reject noncanonical serialization, duplicates and oversized inputs.
pub fn decode<T: DeserializeOwned + Serialize>(body: &[u8]) -> Result<T> {
    ensure!(
        !body.is_empty() && body.len() <= MAX_RECEIPT_BYTES,
        "invalid receipt size"
    );
    let value: T = serde_json::from_slice(body)?;
    ensure!(encode(&value)? == body, "noncanonical receipt");
    Ok(value)
}

/// Validate a fixed-length lowercase hexadecimal digest.
pub fn sha(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Exact identity of the ordered native command sequence.
pub fn command_identity(commands: &[Command]) -> Result<Identity> {
    Ok(Identity {
        count: commands.len(),
        sha256: crate::digest(&encode(&commands)?),
    })
}

/// Derive the identical artifact name used by CI.
pub fn receipt_name(scope: &Scope, partition: u32) -> String {
    format!(
        "feature-powerset-{}-attempt-{}-{partition}",
        scope.run, scope.attempt
    )
}

/// Native alias witnesses are physically checked only by the first reduced partition.
pub fn expected_witnesses(mode: Mode, partition: u32) -> Vec<Command> {
    if mode == Mode::Reduced && partition == PARTITIONS[0] {
        crate::proof::witness_commands()
    } else {
        Vec::new()
    }
}

fn validate_rows(receipt: &Receipt) -> Result<()> {
    ensure!(!receipt.rows.is_empty(), "empty partition receipt");
    let mut last = 0;
    for (index, command) in &receipt.rows {
        ensure!(
            *index > last
                && *index <= receipt.inventory.count
                && command.starts_with(&[
                    "cargo".to_owned(),
                    "check".to_owned(),
                    "--locked".to_owned()
                ])
                && command.iter().all(|arg| !arg.is_empty()),
            "invalid actual command"
        );
        last = *index;
    }
    Ok(())
}

/// Require exact source/partition scope, complete identity and valid actual progress rows.
pub fn validate_receipt(receipt: &Receipt, scope: &Scope, partition: u32) -> Result<()> {
    ensure!(
        &receipt.scope == scope && receipt.partition == partition,
        "wrong run, attempt, source or partition"
    );
    let tools = &receipt.toolchain;
    ensure!(
        !tools.rustc.is_empty()
            && !tools.cargo.is_empty()
            && !tools.hack.is_empty()
            && sha(&tools.hack_sha256, 64),
        "invalid toolchain identity"
    );
    ensure!(
        receipt.inventory.count > 0 && sha(&receipt.inventory.sha256, 64),
        "invalid inventory identity"
    );
    validate_rows(receipt)?;
    ensure!(
        receipt.witnesses == expected_witnesses(receipt.mode, partition),
        "invalid alias witness coverage"
    );
    Ok(())
}

pub(super) fn validate_file_size(size: u64) -> Result<()> {
    ensure!(
        size <= MAX_RECEIPT_BYTES as u64,
        "invalid partition receipt file"
    );
    Ok(())
}
