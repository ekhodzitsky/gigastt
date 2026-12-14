//! Reuse only accepted physical performance results with proven identical inputs.

pub mod api;
pub mod commands;
pub mod git;
pub mod receipt;
pub mod search;
pub mod software;

use clap::ValueEnum;
use std::{error::Error, fmt};

pub const WORKFLOW: &str = ".github/workflows/ci.yml";
pub const SELF: &str = "scripts/ci/identity-tools";
pub const MAX_RECEIPT: usize = 16384;
pub const MAX_ACCEPTED_ANCHORS: usize = 8;
pub const MAX_CANDIDATE_COMMITS: usize = 32;
pub const ANCHOR_SEARCH_SECONDS: u64 = 90;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
pub enum Role {
    Bench,
    Decode,
    Mel,
    Resample,
    Transcript,
    Tokenizer,
    Speaker,
    /// Historical combined measurements have no per-head runner identity.
    Asr,
    Rnnt,
    #[value(name = "e2e-rnnt")]
    E2eRnnt,
}

impl Role {
    /// Names in the ASR report use underscores, whereas CLI and receipt names use hyphens.
    pub fn asr_head(self) -> Option<&'static str> {
        match self {
            Self::Rnnt => Some("rnnt"),
            Self::E2eRnnt => Some("e2e_rnnt"),
            _ => None,
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bench => "bench",
            Self::Decode => "decode",
            Self::Mel => "mel",
            Self::Resample => "resample",
            Self::Transcript => "transcript",
            Self::Tokenizer => "tokenizer",
            Self::Speaker => "speaker",
            Self::Asr => "asr",
            Self::Rnnt => "rnnt",
            Self::E2eRnnt => "e2e-rnnt",
        })
    }
}

/// Distinguish a proven mismatch from unavailable evidence; never expose raw ambient data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofError {
    Mismatch(String),
    Unavailable(&'static str),
}

pub type Result<T> = std::result::Result<T, ProofError>;

impl fmt::Display for ProofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch(reason) => f.write_str(reason),
            Self::Unavailable(kind) => f.write_str(kind),
        }
    }
}

impl Error for ProofError {}

impl From<std::io::Error> for ProofError {
    fn from(error: std::io::Error) -> Self {
        let kind = match error.kind() {
            std::io::ErrorKind::NotFound => "FileNotFoundError",
            std::io::ErrorKind::PermissionDenied => "PermissionError",
            std::io::ErrorKind::AlreadyExists => "FileExistsError",
            _ => "OSError",
        };
        Self::Unavailable(kind)
    }
}

impl From<serde_json::Error> for ProofError {
    fn from(_: serde_json::Error) -> Self {
        Self::Unavailable("ValueError")
    }
}

impl From<zip::result::ZipError> for ProofError {
    fn from(_: zip::result::ZipError) -> Self {
        Self::Unavailable("BadZipFile")
    }
}

impl From<std::string::FromUtf8Error> for ProofError {
    fn from(_: std::string::FromUtf8Error) -> Self {
        Self::Unavailable("ValueError")
    }
}

impl From<std::num::ParseIntError> for ProofError {
    fn from(_: std::num::ParseIntError) -> Self {
        Self::Unavailable("ValueError")
    }
}

/// Convert missing or unequal evidence into an explicit physical-result requirement.
pub fn require(ok: bool, reason: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(ProofError::Mismatch(reason.to_owned()))
    }
}

/// Keep diagnostic stage fixed; never print commands, paths, or environment values.
pub fn stage<T>(label: &str, result: Result<T>) -> Result<T> {
    result.map_err(|error| match error {
        ProofError::Mismatch(reason) => ProofError::Mismatch(format!("{label}: {reason}")),
        ProofError::Unavailable(kind) => {
            ProofError::Mismatch(format!("{label} unavailable ({kind})"))
        }
    })
}

pub fn missing() -> ProofError {
    ProofError::Unavailable("KeyError")
}

pub fn hex_sha(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
