//! Separate immutable comparison builds and measured executable identities.
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

pub mod benchmark;
mod cancel;
pub use cancel::{check as check_cancellation, install as install_cancellation};
pub mod build;
pub mod pair;
pub mod runner;
pub mod speaker;
pub mod worktrees;

pub const ROLES: [&str; 2] = ["base", "candidate"];

pub fn repository_root() -> Result<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    path.canonicalize().context("missing repository root")
}

pub fn is_commit(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn absolute(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return Ok(path.canonicalize()?);
    }
    if !path.is_absolute() {
        return absolute(&std::env::current_dir()?.join(path));
    }
    let parent = path.parent().context("missing path parent")?;
    let name = path.file_name().context("missing path name")?;
    Ok(absolute(parent)?.join(name))
}

pub fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub fn hex(hash: &[u8]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let size = file.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        hash.update(&buffer[..size]);
    }
    Ok(hex(&hash.finalize()))
}

pub fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer_pretty(&mut file, data)?;
    file.write_all(b"\n")?;
    Ok(())
}

/// Explicit comparison worktrees must not inherit the calling Git hook context.
pub fn git_command(root: &Path) -> Command {
    let mut command = Command::new("git");
    command.current_dir(root);
    for name in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_IMPLICIT_WORK_TREE",
    ] {
        command.env_remove(name);
    }
    command
}

pub fn git_bytes(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let output = git_command(root).args(args).output()?;
    ensure!(
        output.status.success(),
        "Git {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(output.stdout)
}

pub fn git(root: &Path, args: &[&str]) -> Result<String> {
    Ok(String::from_utf8(git_bytes(root, args)?)?.trim().to_owned())
}

pub fn immutable_revision(root: &Path, reference: &str) -> Result<String> {
    let commit = git(
        root,
        &[
            "rev-parse",
            "--verify",
            "--end-of-options",
            &format!("{reference}^{{commit}}"),
        ],
    )?;
    ensure!(is_commit(&commit), "expected full commit SHA");
    Ok(commit)
}

pub fn checked(command: &mut Command) -> Result<()> {
    let status = command.status()?;
    ensure!(
        status.success(),
        "process {:?} failed: {status}",
        command.get_program()
    );
    Ok(())
}

pub fn finish(result: Result<()>) {
    if let Err(error) = result {
        eprintln!("revision comparison failed: {error:#}");
        std::process::exit(1);
    }
}
