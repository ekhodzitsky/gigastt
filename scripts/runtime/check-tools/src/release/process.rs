//! Run checked binaries with sanitized model/runtime environment and strict timeout.

use anyhow::{Context, Result, bail};
use std::{
    env,
    ffi::OsStr,
    io::{Read, Seek, SeekFrom},
    path::Path,
    process::Command,
    time::Duration,
};
use wait_timeout::ChildExt;

const TIMEOUT: Duration = Duration::from_secs(30);
const PREFIXES: [&str; 9] = [
    "GIGASTT_",
    "ORT_",
    "MKL_",
    "OMP_",
    "KMP_",
    "LD_",
    "OPENBLAS_",
    "RUST_LOG",
    "XDG_",
];

pub(super) struct Runner<'a> {
    binary: &'a Path,
    work: &'a Path,
    home: &'a Path,
}

pub(super) struct Output {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

impl Output {
    pub fn combined(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }
}

impl<'a> Runner<'a> {
    pub fn new(binary: &'a Path, work: &'a Path, home: &'a Path) -> Self {
        Self { binary, work, home }
    }

    pub fn run(&self, args: &[&str]) -> Result<Output> {
        let mut stdout = tempfile::tempfile()?;
        let mut stderr = tempfile::tempfile()?;
        let mut child = self
            .command(args)
            .stdout(stdout.try_clone()?)
            .stderr(stderr.try_clone()?)
            .spawn()
            .context("start packaged application")?;
        let Some(status) = child.wait_timeout(TIMEOUT)? else {
            child.kill()?;
            child.wait()?;
            bail!("Packaged application timed out");
        };
        Ok(Output {
            success: status.success(),
            stdout: read_output(&mut stdout)?,
            stderr: read_output(&mut stderr)?,
        })
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(self.binary);
        command
            .args(args)
            .current_dir(self.work)
            .env_clear()
            .envs(env::vars_os().filter(|(name, _)| keep_env(name)))
            .env("HOME", self.home)
            .env("XDG_CACHE_HOME", self.home.join("cache"))
            .env("XDG_CONFIG_HOME", self.home.join("config"))
            .env("GIGASTT_OFFLINE", "1")
            .env("RUST_LOG", "error");
        command
    }
}

fn keep_env(name: &OsStr) -> bool {
    !PREFIXES
        .iter()
        .any(|prefix| name.to_string_lossy().starts_with(prefix))
}

fn read_output(file: &mut std::fs::File) -> Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}
