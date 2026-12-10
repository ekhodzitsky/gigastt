//! Hosted orchestration for independent role builds and paired measurement.
use anyhow::Result;
use clap::Args;
use std::path::PathBuf;

#[derive(Args)]
pub struct MeasureArgs {
    pub base: String,
    pub candidate: String,
    pub output: PathBuf,
    #[arg(long)]
    pub base_source: PathBuf,
    #[arg(long)]
    pub candidate_source: PathBuf,
    #[arg(long)]
    pub base_target: PathBuf,
    #[arg(long)]
    pub candidate_target: PathBuf,
}

#[cfg(target_os = "linux")]
mod build;
#[cfg(target_os = "linux")]
mod cancel;
#[cfg(target_os = "linux")]
mod hosted;

#[cfg(target_os = "linux")]
pub fn run(repository: &crate::identity::Repository<'_>, args: MeasureArgs) -> Result<()> {
    cancel::install()?;
    hosted::measure(repository, args)
}

#[cfg(not(target_os = "linux"))]
pub fn run(_: &crate::identity::Repository<'_>, _: MeasureArgs) -> Result<()> {
    anyhow::bail!("qualified tokenizer measurement requires hosted Linux")
}
