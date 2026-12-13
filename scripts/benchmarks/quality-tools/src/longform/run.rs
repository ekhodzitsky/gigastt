//! Serial, VAD, parallel, and short geometry sweeps with bounded subprocesses.
use super::{Case, Common, HEADS, cases, require_limits, shifted_pcm, transcribe_args};
use crate::{
    alignment::edits, checked_audio, create_output, digest, measure, normalize, prepare::Manifest,
    read_json, wav, write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Args)]
pub struct RunOptions {
    #[command(flatten)]
    pub common: Common,
    #[arg(long)]
    pub binary: PathBuf,
    #[arg(long,num_args=0..)]
    pub modes: Option<Vec<String>>,
}

#[derive(Args)]
pub struct PerformanceOptions {
    #[command(flatten)]
    pub common: Common,
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
}

pub fn run(options: &RunOptions, manifest: &Manifest, manifest_path: &Path) -> Result<()> {
    let limits = require_limits()?;
    let output = create_output(&options.common.output)?;
    write_json(
        &output.join("metadata.json"),
        &metadata(options, &limits, manifest_path)?,
    )?;
    let mut results = Vec::new();
    for case in cases(manifest) {
        let modes = options.modes.as_deref().unwrap_or_default();
        if !modes.is_empty() && !modes.iter().any(|mode| mode == case.mode) {
            continue;
        }
        let result = run_case(options, &output, &case)?;
        println!(
            "{} {} {} {}",
            case.key(),
            result.get("sdi").unwrap_or(&Value::Null),
            result["wall_seconds"],
            result["peak_rss_kib"]
        );
        results.push(result);
        write_json(&output.join("results.json"), &results)?;
    }
    fs::remove_file(output.join("input.wav"))?;
    Ok(())
}

fn metadata(options: &RunOptions, limits: &super::Limits, manifest: &Path) -> Result<Value> {
    let cpu = fs::read_to_string("/proc/cpuinfo")?;
    let cpu = cpu
        .split_once("model name")
        .map_or(cpu.as_str(), |(_, rest)| rest)
        .lines()
        .next()
        .unwrap_or_default();
    let mut models = serde_json::Map::new();
    for entry in fs::read_dir(&options.common.models)? {
        let path = entry?.path();
        if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("onnx" | "txt")
        ) {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .context("model filename")?;
            models.insert(name.to_owned(), json!(digest(&path)?));
        }
    }
    Ok(
        json!({"binary_sha256":digest(&options.binary)?,"manifest_sha256":digest(manifest)?,
        "platform":measure::platform()?,"cgroup":limits.group,"memory_max":limits.ceiling,
        "memory_swap_max":fs::read_to_string(limits.path.join("memory.swap.max"))?.trim(),
        "cpu":cpu,"encoder_threads":4,"case_timeout_seconds":120,"models":models}),
    )
}

fn run_case(options: &RunOptions, output: &Path, case: &Case<'_>) -> Result<Value> {
    let sample = case.sample;
    let source = options.common.audio.join(&sample.file);
    checked_audio(&source, &sample.sha256)?;
    let layout = sample.layout();
    let mut data = wav::pcm(&source, layout)?;
    if case.mode == "short" {
        data.truncate(20 * layout.rate as usize * layout.frame_bytes());
    }
    let input = output.join("input.wav");
    wav::write(&input, &shifted_pcm(&data, layout, case.shift)?, layout)?;
    let stem = output.join(case.key());
    let dest = stem.with_extension("json");
    let mut args = transcribe_args(&input, &options.common.models, case.head, &dest)?;
    args.extend([
        "--file-window-concurrency".to_owned(),
        if case.mode == "parallel" { "2" } else { "1" }.to_owned(),
    ]);
    if case.mode == "vad" {
        args.push("--vad".to_owned());
    }
    let timing = measure::timed(&options.binary, &args, &stem, 120)?;
    let transcript: Value = read_json(&dest)?;
    let duration = data.len() as f64 / (layout.rate as usize * layout.frame_bytes()) as f64
        + case.shift as f64;
    case_result(case, &transcript, duration, &timing)
}

fn case_result(
    case: &Case<'_>,
    transcript: &Value,
    duration: f64,
    timing: &measure::TimedOutput,
) -> Result<Value> {
    let words = transcript["words"].as_array().context("transcript words")?;
    for pair in words.windows(2) {
        let a = pair[0]["start"].as_f64().context("word start")?;
        let b = pair[1]["start"].as_f64().context("word start")?;
        ensure!(a <= b, "non-monotonic timestamps: {}", case.key());
    }
    let text = transcript["text"].as_str().context("transcript text")?;
    let mut result = json!({"id":case.key(),"head":case.head,"sample":case.sample.id,"shift":case.shift,
        "mode":case.mode,"wall_seconds":timing.wall_seconds,"peak_rss_kib":timing.peak_rss_kib,
        "audio_seconds":duration,"text":text});
    if case.mode != "short" {
        let reference = normalize::longform(&case.sample.reference);
        result["reference_words"] = json!(reference.len());
        result["sdi"] = json!(edits(&reference, &normalize::longform(text)));
    }
    Ok(result)
}

pub fn performance(options: &PerformanceOptions, manifest: &Manifest) -> Result<()> {
    require_limits()?;
    let output = create_output(&options.common.output)?;
    let sample = manifest
        .samples
        .first()
        .context("missing official recording")?;
    let source = options.common.audio.join(&sample.file);
    checked_audio(&source, &sample.sha256)?;
    let mut results = Vec::new();
    for head in HEADS {
        for repeat in 0..3 {
            let mut order = [
                ("baseline", &options.baseline),
                ("candidate", &options.candidate),
            ];
            if repeat % 2 != 0 {
                order.reverse();
            }
            for (variant, binary) in order {
                let key = format!("{head}-{repeat}-{variant}");
                let stem = output.join(&key);
                let args = transcribe_args(
                    &source,
                    &options.common.models,
                    head,
                    &stem.with_extension("json"),
                )?;
                let timing = measure::timed(binary, &args, &stem, 120)?;
                results.push(json!({"head":head,"repeat":repeat,"variant":variant,"wall_seconds":timing.wall_seconds,
                    "peak_rss_kib":timing.peak_rss_kib,"audio_seconds":sample.seconds.context("missing audio duration")?}));
                write_json(&output.join("results.json"), &results)?;
                println!("{key} {} {}", timing.wall_seconds, timing.peak_rss_kib);
            }
        }
    }
    Ok(())
}
