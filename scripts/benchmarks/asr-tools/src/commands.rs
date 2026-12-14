//! Run trusted subprocesses with original isolation, complete logs and bounded timeouts.

use anyhow::{Context, Result, bail, ensure};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    process::{Child, Command, ExitStatus, Output},
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

fn process(root: &Path, program: &str, args: &[&str]) -> Command {
    let mut command = Command::new(program);
    command.current_dir(root).args(args);
    if program == "git" {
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
    }
    command
}

pub fn command(root: &Path, args: &[&str]) -> Result<Output> {
    let (program, args) = args.split_first().context("missing command")?;
    let result = process(root, program, args).output()?;
    ensure!(
        result.status.success(),
        "command failed: {program} {args:?} ({})",
        result.status
    );
    Ok(result)
}

pub fn text(root: &Path, args: &[&str]) -> Result<String> {
    Ok(String::from_utf8(command(root, args)?.stdout)?
        .trim()
        .to_owned())
}

pub fn run(root: &Path, args: &[&str]) -> Result<()> {
    let (program, args) = args.split_first().context("missing command")?;
    let status = process(root, program, args).status()?;
    ensure!(
        status.success(),
        "command failed: {program} {args:?} ({status})"
    );
    Ok(())
}

fn wait(child: &mut Child, timeout: Duration) -> Result<ExitStatus> {
    let start = Instant::now();
    loop {
        let remaining = timeout.saturating_sub(start.elapsed());
        let cancellation = gigastt_revision_tools::check_cancellation();
        if remaining.is_zero() || cancellation.is_err() {
            child.kill()?;
            child.wait()?;
            cancellation?;
            bail!("subprocess exceeded {} seconds", timeout.as_secs());
        }
        if let Some(status) = child.wait_timeout(remaining.min(Duration::from_millis(100)))? {
            return Ok(status);
        }
    }
}

fn contents(file: &mut File) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Capture stdout/stderr independently without blocking on pipe buffers.
pub fn capture(command: &mut Command, timeout: Duration) -> Result<Output> {
    let mut stdout = tempfile::tempfile()?;
    let mut stderr = tempfile::tempfile()?;
    let mut child = command
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let status = wait(&mut child, timeout)?;
    Ok(Output {
        status,
        stdout: contents(&mut stdout)?,
        stderr: contents(&mut stderr)?,
    })
}

/// Stream build output to the exact raw evidence paths, retaining them even on failure.
pub fn logged(
    command: &mut Command,
    stdout: &Path,
    stderr: &Path,
    timeout: Duration,
) -> Result<()> {
    let mut child = command
        .stdout(File::create(stdout)?)
        .stderr(File::create(stderr)?)
        .spawn()?;
    let status = wait(&mut child, timeout)?;
    ensure!(status.success(), "build failed: {status}");
    Ok(())
}

pub fn combined(output: &Output) -> Result<String> {
    let mut text = String::from_utf8(output.stdout.clone())?;
    text.push_str(&String::from_utf8(output.stderr.clone())?);
    Ok(text)
}
