//! Bounded child runs retain exact stdout/stderr bytes and timeout state.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{Read, Seek},
    path::Path,
    process::Command,
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

pub(super) const TIMEOUT: Duration = Duration::from_secs(180);

pub(super) struct Invocation<'a> {
    pub binary: &'a Path,
    pub cwd: &'a Path,
    pub test: &'a str,
    pub list: bool,
    pub backend: Option<&'a str>,
    pub merged: bool,
}

impl Invocation<'_> {
    pub fn args(&self) -> Vec<&str> {
        let mut args = vec![self.test, "--ignored", "--exact"];
        if self.list {
            args.push("--list");
        } else {
            args.extend(["--test-threads=1", "--nocapture"]);
        }
        args
    }

    fn command(&self) -> Command {
        let mut command = Command::new(self.binary);
        command.current_dir(self.cwd).args(self.args());
        if let Some(backend) = self.backend {
            command.env("GIGASTT_SPEAKER_RESOURCE_BACKEND", backend);
        }
        command
    }
}

pub(super) struct Captured {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub status: Option<i32>,
    pub timed_out: bool,
}

impl Captured {
    pub fn check(&self) -> Result<()> {
        ensure!(!self.timed_out, "speaker subprocess timed out");
        ensure!(
            self.status == Some(0),
            "speaker subprocess failed: {:?}",
            self.status
        );
        Ok(())
    }

    pub fn combined(&self) -> Vec<u8> {
        let mut bytes = self.stdout.clone();
        bytes.extend(&self.stderr);
        bytes
    }
}

fn read(mut file: File) -> Result<Vec<u8>> {
    file.rewind()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub(super) fn capture(invocation: &Invocation<'_>) -> Result<Captured> {
    capture_with_timeout(invocation, TIMEOUT)
}

fn capture_with_timeout(invocation: &Invocation<'_>, timeout: Duration) -> Result<Captured> {
    // Temp files preserve partial output without blocking the child on pipe capacity.
    let stdout = tempfile::tempfile()?;
    let stderr = if invocation.merged {
        stdout.try_clone()?
    } else {
        tempfile::tempfile()?
    };
    let mut child = invocation
        .command()
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let (status, timed_out) = wait(&mut child, timeout)?;
    let stdout = read(stdout)?;
    let stderr = if invocation.merged {
        Vec::new()
    } else {
        read(stderr)?
    };
    Ok(Captured {
        stdout,
        stderr,
        status: status.code(),
        timed_out,
    })
}

fn wait(
    child: &mut std::process::Child,
    timeout: Duration,
) -> Result<(std::process::ExitStatus, bool)> {
    let start = Instant::now();
    loop {
        let elapsed = start.elapsed();
        if elapsed >= timeout || crate::cancel::check().is_err() {
            child.kill()?;
            return Ok((child.wait()?, true));
        }
        let waited = child.wait_timeout((timeout - elapsed).min(Duration::from_millis(100)));
        match waited {
            Ok(Some(status)) => return Ok((status, false)),
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("wait for speaker comparison child");
            }
        }
    }
}

#[cfg(test)]
mod tests;
