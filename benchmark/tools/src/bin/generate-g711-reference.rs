//! Regenerate the independent mu-law codepoint oracle using FFmpeg.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use gigastt_benchmark_tools::{create_parent, repo_root};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};

#[derive(Parser)]
#[command(about = "Regenerate the independent FFmpeg mu-law codepoint oracle.")]
struct Cli {
    /// Override the fixture output (for checking without modifying tracked files).
    #[arg(long)]
    output: Option<PathBuf>,
}

fn main() -> Result<()> {
    let output = match Cli::parse().output {
        Some(path) => path,
        None => repo_root()?
            .join("crates/gigastt-core/tests/fixtures/telephony/pcmu_codepoints_ffmpeg.pcm"),
    };
    create_parent(&output)?;
    let mut process = Command::new("ffmpeg")
        .args([
            "-y", "-v", "error", "-f", "mulaw", "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-f",
            "s16le",
        ])
        .arg(&output)
        .stdin(Stdio::piped())
        .spawn()?;
    let data: Vec<u8> = (0..=255).collect();
    process
        .stdin
        .take()
        .context("FFmpeg stdin missing")?
        .write_all(&data)?;
    ensure!(process.wait()?.success(), "FFmpeg failed");
    ensure!(
        fs::metadata(output)?.len() == 512,
        "expected 256 signed PCM16 codepoints"
    );
    Ok(())
}
