//! Manage benchmark-local server lifetime and sample host process memory.
use crate::round;
use anyhow::{Context, Result};
use std::{
    fs,
    net::TcpListener,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub struct Config<'a> {
    pub binary: &'a str,
    pub port: u16,
    pub variant: &'a str,
    pub pool_size: u32,
    pub encoder_threads: Option<u32>,
    pub model_dir: Option<&'a Path>,
}

pub struct Server {
    child: Child,
    stderr: tempfile::NamedTempFile,
}

impl Server {
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Check for an early server exit without blocking startup.
    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    pub fn start(config: &Config<'_>) -> Result<Self> {
        let stderr = tempfile::NamedTempFile::new()?;
        let mut command = Command::new(config.binary);
        command.args([
            "serve",
            "--port",
            &config.port.to_string(),
            "--pool-size",
            &config.pool_size.to_string(),
            "--model-variant",
            config.variant,
            "--punctuation",
            "off",
            "--itn",
            "off",
        ]);
        if let Some(threads) = config.encoder_threads {
            command.args(["--encoder-intra-threads", &threads.to_string()]);
        }
        if let Some(model_dir) = config.model_dir {
            command.arg("--model-dir").arg(model_dir);
        }
        let child = command
            .env("RUST_LOG", "error")
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr.reopen()?))
            .spawn()
            .context("start benchmark server")?;
        Ok(Self { child, stderr })
    }

    pub fn stop(&mut self) -> Result<String> {
        if self.child.try_wait()?.is_none() {
            #[cfg(unix)]
            if let Ok(pid) = i32::try_from(self.child.id()) {
                let _ = nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(pid),
                    nix::sys::signal::Signal::SIGTERM,
                );
            }
            #[cfg(not(unix))]
            self.child.kill()?;
            let deadline = Instant::now() + Duration::from_secs(15);
            while self.child.try_wait()?.is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(50));
            }
            if self.child.try_wait()?.is_none() {
                self.child.kill()?;
            }
            self.child.wait()?;
        }
        let stderr = fs::read(self.stderr.path())?;
        Ok(String::from_utf8_lossy(&stderr).into_owned())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub fn free_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

pub fn command_text(name: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(name)
        .args(args)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

pub fn rss_mb(pid: u32) -> Option<f64> {
    let text = command_text("ps", &["-o", "rss=", "-p", &pid.to_string()])?;
    let kib: u64 = text.parse().ok()?;
    Some(round(kib as f64 / 1024.0, 1))
}

fn statm_rss_mb(pid: u32) -> Option<f64> {
    let statm = fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    let page_size: u64 = command_text("getconf", &["PAGESIZE"])?.parse().ok()?;
    Some(round(
        pages.checked_mul(page_size)? as f64 / (1024.0 * 1024.0),
        1,
    ))
}

pub fn edge_rss_mb(pid: u32) -> Option<f64> {
    if let Some(rss) = statm_rss_mb(pid) {
        return Some(rss);
    }
    if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status"))
        && let Some(value) = status
            .lines()
            .find(|line| line.starts_with("VmRSS:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| value.parse::<u64>().ok())
    {
        return Some(round(value as f64 / 1024.0, 1));
    }
    rss_mb(pid)
}

pub fn footprint_mb(pid: u32) -> Option<f64> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let text = command_text("/usr/bin/footprint", &[&pid.to_string()])?;
    for line in text.lines().filter(|line| line.contains("Footprint:")) {
        if let Some(value) = line
            .split_whitespace()
            .skip_while(|part| *part != "Footprint:")
            .nth(1)
        {
            return value.parse::<f64>().ok();
        }
    }
    None
}
