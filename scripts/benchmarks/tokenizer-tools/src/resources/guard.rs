//! Hosted Linux resource guard with bounded subprocesses and terminal receipts.
use super::{MARGIN, MAX_BYTES, MAX_SECONDS, MIN_FREE, summary};
use crate::write_json;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

pub struct ResourceGuard {
    pub output: PathBuf,
    pub targets: [PathBuf; 2],
    pub start: Instant,
    samples: Vec<Value>,
}

impl ResourceGuard {
    pub fn new(output: PathBuf, targets: [PathBuf; 2]) -> Self {
        Self {
            output,
            targets,
            start: Instant::now(),
            samples: Vec::new(),
        }
    }

    fn event(&mut self, row: Value) -> Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.output.join("resource-samples.jsonl"))?;
        writeln!(file, "{}", serde_json::to_string(&row)?)?;
        self.samples.push(row);
        Ok(())
    }

    fn size(&mut self, path: &Path) -> Result<u64> {
        self.size_with(path, &mut du)
    }
    fn size_with(
        &mut self,
        path: &Path,
        measure: &mut impl FnMut(&Path) -> Result<Du>,
    ) -> Result<u64> {
        if !path.exists() {
            return Ok(0);
        }
        for attempt in 0..3 {
            let result = measure(path)?;
            if let Some(size) = result.size() {
                return Ok(size);
            }
            self.event(json!({"du_error":result.stderr,"du_exit":result.code,
                "partial_stdout":result.stdout,"attempt":attempt,"target":path}))?;
            if attempt < 2 {
                thread::sleep(Duration::from_millis(100));
            }
        }
        anyhow::bail!("unable to measure tokenizer target bytes")
    }

    fn snapshot(&mut self) -> Result<Value> {
        let mut free = u64::MAX;
        for path in std::iter::once(&self.output).chain(&self.targets) {
            let stat = nix::sys::statvfs::statvfs(path)?;
            let bytes = stat
                .blocks_available()
                .checked_mul(stat.fragment_size())
                .context("free space overflow")?;
            free = free.min(bytes);
        }
        let targets = self.targets.clone();
        let total = self
            .size(&targets[0])?
            .checked_add(self.size(&targets[1])?)
            .context("target size overflow")?;
        let row =
            json!({"seconds":self.start.elapsed().as_secs_f64(),"free":free,"target_bytes":total});
        self.event(row.clone())?;
        Ok(row)
    }

    pub fn check(&mut self) -> Result<()> {
        let row = self.snapshot()?;
        ensure!(
            row["seconds"].as_f64().context("resource time")? < MAX_SECONDS
                && row["free"].as_u64().context("resource free space")? > MIN_FREE + MARGIN
                && row["target_bytes"]
                    .as_u64()
                    .context("resource target bytes")?
                    < MAX_BYTES - MARGIN,
            "tokenizer comparison resource guard exceeded"
        );
        Ok(())
    }

    pub fn terminal(&mut self, error: Option<String>) -> Result<()> {
        let mut receipt = json!({"terminal_error":error});
        match self.snapshot() {
            Ok(row) => receipt["final"] = row,
            Err(error) => receipt["terminal_snapshot_error"] = json!(error.to_string()),
        }
        let measured = summary(&self.samples)?;
        for (key, value) in measured.as_object().context("invalid resource summary")? {
            receipt[key] = value.clone();
        }
        write_json(&self.output.join("terminal-resource.json"), &receipt)
    }
}

struct Du {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Du {
    fn size(&self) -> Option<u64> {
        let mut fields = self.stdout.split_whitespace();
        let size = fields.next()?;
        fields.next()?;
        if self.code == 0 && size.bytes().all(|b| b.is_ascii_digit()) {
            size.parse().ok()
        } else {
            None
        }
    }
}

fn read_file(mut file: File) -> Result<String> {
    file.rewind()?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

fn du(path: &Path) -> Result<Du> {
    // Temp files avoid pipe backpressure while enforcing the original deadline.
    let stdout = tempfile::tempfile()?;
    let stderr = tempfile::tempfile()?;
    let mut child = Command::new("du")
        .args(["-s", "--block-size=1"])
        .arg(path)
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let status = match child.wait_timeout(Duration::from_secs(10))? {
        Some(status) => status,
        None => {
            child.kill()?;
            child.wait()?;
            anyhow::bail!("tokenizer du timed out");
        }
    };
    Ok(Du {
        code: status.code().unwrap_or(-1),
        stdout: read_file(stdout)?,
        stderr: read_file(stderr)?,
    })
}

#[cfg(test)]
mod tests;
