//! Frozen long-form geometry diagnostics using the original measurement protocol.
mod compare;
mod pause;
mod residual;
mod run;

use crate::{
    home_models,
    measure::path_arg,
    prepare::{Manifest, Sample},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub use compare::{CompareOptions, compare};
pub use pause::{PauseOptions, pause, quiet_boundary};
pub use residual::{ResidualOptions, residuals};
pub use run::{PerformanceOptions, RunOptions, performance, run};

pub const HEADS: [&str; 3] = ["rnnt", "e2e_rnnt", "ml_ctc"];
pub const SHIFTS: [usize; 3] = [0, 3, 22];

pub struct Case<'a> {
    sample: &'a Sample,
    head: &'a str,
    shift: usize,
    mode: &'a str,
}

impl Case<'_> {
    fn key(&self) -> String {
        format!(
            "{}-{}-{}-{}",
            self.sample.id, self.head, self.shift, self.mode
        )
    }
}

fn cases(manifest: &Manifest) -> Vec<Case<'_>> {
    let mut result = Vec::new();
    for sample in &manifest.samples {
        let modes: Vec<&str> = sample
            .modes
            .as_ref()
            .map(|m| m.iter().map(String::as_str).collect())
            .unwrap_or_else(|| vec!["serial"]);
        for head in HEADS {
            for shift in SHIFTS {
                for mode in modes.iter().filter(|mode| **mode != "short") {
                    result.push(Case {
                        sample,
                        head,
                        shift,
                        mode,
                    });
                }
            }
            if modes.contains(&"short") {
                result.push(Case {
                    sample,
                    head,
                    shift: 0,
                    mode: "short",
                });
            }
        }
    }
    result
}

struct Limits {
    group: String,
    path: PathBuf,
    ceiling: String,
}

fn require_limits() -> Result<Limits> {
    let content = fs::read_to_string("/proc/self/cgroup")?;
    let group = content
        .trim()
        .rsplit("::")
        .next()
        .context("missing cgroup")?;
    let path = Path::new("/sys/fs/cgroup").join(group.trim_start_matches('/'));
    let ceiling = fs::read_to_string(path.join("memory.max"))?
        .trim()
        .to_owned();
    validate_limits(group, &ceiling)?;
    Ok(Limits {
        group: group.to_owned(),
        path,
        ceiling,
    })
}

pub fn validate_limits(group: &str, ceiling: &str) -> Result<()> {
    ensure!(
        group.ends_with(".service") && !group.contains("app-orca") && ceiling != "max",
        "run in a separate systemd service with MemoryMax; see the guide"
    );
    Ok(())
}

#[derive(Args)]
pub struct Common {
    #[arg(long)]
    pub audio: PathBuf,
    #[arg(long,default_value_os_t=home_models())]
    pub models: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
}

fn transcribe_args(audio: &Path, models: &Path, head: &str, output: &Path) -> Result<Vec<String>> {
    Ok(vec![
        "transcribe".to_owned(),
        path_arg(audio)?,
        "--model-dir".to_owned(),
        path_arg(models)?,
        "--model-variant".to_owned(),
        head.to_owned(),
        "--offline".to_owned(),
        "--punctuation".to_owned(),
        "off".to_owned(),
        "--itn".to_owned(),
        "off".to_owned(),
        "--encoder-intra-threads".to_owned(),
        "4".to_owned(),
        "--format".to_owned(),
        "json".to_owned(),
        "--output".to_owned(),
        path_arg(output)?,
    ])
}

fn shifted_pcm(data: &[u8], layout: crate::wav::Layout, shift: usize) -> Result<Vec<u8>> {
    let silence = shift
        .checked_mul(layout.rate as usize)
        .and_then(|n| n.checked_mul(layout.frame_bytes()))
        .context("shift too large")?;
    let mut output = vec![0; silence];
    output.extend_from_slice(data);
    Ok(output)
}
