//! Native Cargo Hack coverage proof and fail-closed partition receipts.

pub mod proof;
pub mod shards;

use anyhow::{Context, Result, ensure};
pub use gigastt_tool_support::{digest, file_digest};
use std::process::Command;

/// Run a command and require successful UTF-8 output.
pub fn output(command: &[&str]) -> Result<String> {
    let program = command.first().context("empty command")?;
    let result = Command::new(program).args(&command[1..]).output()?;
    ensure!(
        result.status.success(),
        "command failed: {command:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(String::from_utf8(result.stdout)?)
}

/// Run a native check with inherited logs; any failure is fatal.
pub fn run(command: &[&str]) -> Result<()> {
    let program = command.first().context("empty command")?;
    let status = Command::new(program).args(&command[1..]).status()?;
    ensure!(status.success(), "command failed: {command:?}: {status}");
    Ok(())
}

/// Read the native command syntax without executing shell expressions.
pub fn split_command(line: &str) -> Result<Vec<String>> {
    ensure!(!line.contains('#'), "unreviewed command syntax: {line}");
    shlex::split(line).context("invalid native command quoting")
}
