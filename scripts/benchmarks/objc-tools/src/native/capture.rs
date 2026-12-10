//! Bounded native test process capture with partial log retention.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{Read, Seek},
    process::Command,
    time::Duration,
};
use wait_timeout::ChildExt;

pub(super) struct Captured {
    pub stdout: String,
    pub stderr: String,
    status: Option<i32>,
    timed_out: bool,
}

impl Captured {
    pub fn check(&self) -> Result<()> {
        ensure!(!self.timed_out, "Core ML native probe timed out");
        ensure!(
            self.status == Some(0),
            "Core ML native probe failed: {:?}",
            self.status
        );
        Ok(())
    }
}

fn text(mut file: File) -> Result<String> {
    file.rewind()?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

pub(super) fn run(command: &mut Command, timeout: Duration) -> Result<Captured> {
    let stdout = tempfile::tempfile()?;
    let stderr = tempfile::tempfile()?;
    let mut child = command
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let waited = child.wait_timeout(timeout);
    let (status, timed_out) = match waited {
        Ok(Some(status)) => (status, false),
        Ok(None) => {
            child.kill()?;
            (child.wait()?, true)
        }
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error).context("wait for Core ML probe");
        }
    };
    Ok(Captured {
        stdout: text(stdout)?,
        stderr: text(stderr)?,
        status: status.code(),
        timed_out,
    })
}
