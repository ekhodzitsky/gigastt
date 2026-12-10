//! Inspect publishable repository content without reading unrelated local files.

mod git;
mod history;
mod scanner;

pub use history::{check_event, check_push};
pub use scanner::Scanner;

use std::{fmt, path::PathBuf};

/// Errors are intentionally reported by category, never with private input.
#[derive(Debug, Clone, Copy)]
pub enum Failure {
    Io,
    Invalid,
    Key,
    Git,
    Encoding,
    ReviewedPr,
}

impl fmt::Display for Failure {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(match self {
            Self::Io => "OSError",
            Self::Invalid => "ValueError",
            Self::Key => "KeyError",
            Self::Git => "CalledProcessError",
            Self::Encoding => "UnicodeDecodeError",
            Self::ReviewedPr => "Pull request does not match this checked-out source",
        })
    }
}

impl From<std::io::Error> for Failure {
    fn from(_: std::io::Error) -> Self {
        Self::Io
    }
}

impl From<std::str::Utf8Error> for Failure {
    fn from(_: std::str::Utf8Error) -> Self {
        Self::Encoding
    }
}

impl From<std::string::FromUtf8Error> for Failure {
    fn from(_: std::string::FromUtf8Error) -> Self {
        Self::Encoding
    }
}

impl From<fancy_regex::Error> for Failure {
    fn from(_: fancy_regex::Error) -> Self {
        Self::Invalid
    }
}

impl From<serde_json::Error> for Failure {
    fn from(_: serde_json::Error) -> Self {
        Self::Invalid
    }
}

pub type Result<T> = std::result::Result<T, Failure>;

/// Inputs accepted by the original publication guard.
#[derive(Default)]
pub struct Options {
    pub commit_message_file: Option<PathBuf>,
    pub commit_ranges: Vec<String>,
    pub event_file: Option<PathBuf>,
    pub pre_push: bool,
    pub require_reviewed_pr: bool,
}

/// Check the staged tree, branch and any explicitly requested metadata.
pub fn check(options: &Options) -> Result<Vec<String>> {
    let scanner = Scanner::new()?;
    let mut errors = git::check_index(&scanner)?;
    let branch = git::text(&["branch", "--show-current"])?;
    errors.extend(scanner.scan_text("branch", branch.trim())?);
    if let Some(path) = &options.commit_message_file {
        errors
            .extend(scanner.scan_text("proposed commit message", &std::fs::read_to_string(path)?)?);
    }
    for spec in &options.commit_ranges {
        errors.extend(history::check_commits(
            &scanner,
            history::commit_range(spec)?,
        )?);
    }
    if options.require_reviewed_pr && options.event_file.is_none() {
        return Err(Failure::Invalid);
    }
    if let Some(path) = &options.event_file {
        let reviewed = if options.require_reviewed_pr {
            Some(history::ReviewIdentity::from_env()?)
        } else {
            None
        };
        errors.extend(check_event(&scanner, path, reviewed.as_ref())?);
    }
    if options.pre_push {
        errors.extend(check_push(&scanner, std::io::stdin().lock())?);
    }
    let mut unique = std::collections::HashSet::new();
    errors.retain(|error| unique.insert(error.clone()));
    Ok(errors)
}
