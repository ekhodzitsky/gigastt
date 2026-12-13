//! Bounded subprocess output and cleanup for release tooling.

use crate::model_pack::filesystem::wait_success;
use anyhow::{Result, ensure};
use std::{
    io::{Read, Seek},
    process::{Child, Command, Stdio},
    time::Duration,
};

pub(crate) fn capture(
    mut command: Command,
    timeout: Duration,
    cap: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let mut output = tempfile::tempfile()?;
    let mut child = ChildGuard(command.stdout(Stdio::from(output.try_clone()?)).spawn()?);
    wait_success(&mut child.0, timeout, label)?;
    output.rewind()?;
    let mut raw = Vec::new();
    output.take(cap as u64 + 1).read_to_end(&mut raw)?;
    ensure!(raw.len() <= cap, "{label} exceeded expected metadata size");
    Ok(raw)
}

pub(crate) struct ChildGuard(pub Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}
