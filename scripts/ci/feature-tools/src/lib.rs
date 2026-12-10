//! Native Cargo Hack coverage proof and fail-closed partition receipts.

pub mod proof;
pub mod shards;

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fmt::Write, fs::File, io::Read, path::Path, process::Command};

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

/// SHA-256 of bytes using the same lowercase hexadecimal representation as receipts.
pub fn digest(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

/// Stream executable bytes to hash without materializing the full file.
pub fn file_digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(to_hex(&hasher.finalize()))
}

fn to_hex(bytes: &[u8]) -> String {
    let mut digest = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing to String cannot fail.
        let _ = write!(digest, "{byte:02x}");
    }
    digest
}

/// Read the native command syntax without executing shell expressions.
pub fn split_command(line: &str) -> Result<Vec<String>> {
    ensure!(!line.contains('#'), "unreviewed command syntax: {line}");
    shlex::split(line).context("invalid native command quoting")
}
