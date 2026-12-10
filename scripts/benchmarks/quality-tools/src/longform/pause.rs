//! Ablate midpoint stitching vs the quietest bounded 100 ms seam.
use super::{Case, Common, cases, require_limits, shifted_pcm, transcribe_args};
use crate::{
    alignment::edits,
    checked_audio, create_output, measure, normalize,
    prepare::Manifest,
    read_json,
    wav::{self, Layout},
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Args)]
pub struct PauseOptions {
    #[command(flatten)]
    pub common: Common,
    #[arg(long)]
    pub binary: PathBuf,
    #[arg(long)]
    pub baseline: PathBuf,
}

pub fn pause(options: &PauseOptions, manifest: &Manifest) -> Result<()> {
    require_limits()?;
    let output = create_output(&options.common.output)?;
    let mut results = Vec::new();
    for case in cases(manifest) {
        if case.mode != "serial" || case.sample.layout() != Layout::default() {
            continue;
        }
        let result = measure_case(options, &output, &case)?;
        println!(
            "{} {} -> {}",
            result["id"], result["midpoint_sdi"], result["quiet_sdi"]
        );
        results.push(result);
        write_json(&output.join("results.json"), &results)?;
    }
    Ok(())
}

struct Windows {
    midpoint: Vec<Value>,
    quiet: Vec<Value>,
    windows: Vec<Value>,
}

fn measure_case(options: &PauseOptions, output: &Path, case: &Case<'_>) -> Result<Value> {
    let source = options.common.audio.join(&case.sample.file);
    checked_audio(&source, &case.sample.sha256)?;
    let data = shifted_pcm(
        &wav::pcm(&source, Layout::default())?,
        Layout::default(),
        case.shift,
    )?;
    let key = format!("{}-{}-{}", case.sample.id, case.head, case.shift);
    let windows = measure_windows(options, output, case, &data)?;
    let actual: Value = read_json(&options.baseline.join(format!("{key}-serial.json")))?;
    verify_midpoint(
        actual["words"].as_array().context("actual words")?,
        &windows.midpoint,
        &key,
    )?;
    let reference = normalize::longform(&case.sample.reference);
    let midpoint = words_text(&windows.midpoint)?;
    let quiet = words_text(&windows.quiet)?;
    write_json(
        &output.join(format!("{key}-windows.json")),
        &windows.windows,
    )?;
    Ok(
        json!({"id":key,"head":case.head,"reference_words":reference.len(),
        "midpoint_sdi":edits(&reference,&normalize::longform(&midpoint)),
        "quiet_sdi":edits(&reference,&normalize::longform(&quiet))}),
    )
}

fn measure_windows(
    options: &PauseOptions,
    output: &Path,
    case: &Case<'_>,
    data: &[u8],
) -> Result<Windows> {
    let mut result = Windows {
        midpoint: Vec::new(),
        quiet: Vec::new(),
        windows: Vec::new(),
    };
    for start in (0..data.len() / 2).step_by(22 * 16000) {
        let begin = start * 2;
        let end = ((start + 24 * 16000) * 2).min(data.len());
        let chunk = &data[begin..end];
        let seconds = start as f64 / 16000.0;
        let words = decode_window(options, output, case, chunk)?;
        let words = shift_words(words, seconds)?;
        let seam = seconds + 1.0;
        let quiet = seconds + quiet_boundary(chunk);
        result.midpoint = merge(result.midpoint, &words, seam)?;
        result.quiet = merge(result.quiet, &words, quiet)?;
        result
            .windows
            .push(json!({"start":seconds,"midpoint":seam,"quiet_seam":quiet,"words":words}));
        if end >= data.len() {
            break;
        }
    }
    Ok(result)
}

fn decode_window(
    options: &PauseOptions,
    output: &Path,
    case: &Case<'_>,
    chunk: &[u8],
) -> Result<Vec<Value>> {
    let input = output.join("window.wav");
    wav::write(&input, chunk, Layout::default())?;
    let destination = output.join("window.json");
    let args = transcribe_args(&input, &options.common.models, case.head, &destination)?;
    let mut command = Command::new(&options.binary);
    command.args(args);
    measure::logged(&mut command, &output.join("window.log"), 120)?;
    let transcript: Value = read_json(&destination)?;
    Ok(transcript["words"]
        .as_array()
        .context("window words")?
        .clone())
}

fn shift_words(mut words: Vec<Value>, seconds: f64) -> Result<Vec<Value>> {
    for word in &mut words {
        for key in ["start", "end"] {
            let time = word[key].as_f64().context("word time")?;
            word[key] = json!(time + seconds);
        }
    }
    Ok(words)
}

pub fn quiet_boundary(chunk: &[u8]) -> f64 {
    let audio: Vec<_> = chunk[..chunk.len().min(64000)]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as i64)
        .collect();
    let end = audio.len().min(32000);
    if end < 9600 {
        return 1.0;
    }
    let mut best: Option<(f64, f64, f64)> = None;
    for i in (4000..=end - 5600).step_by(320) {
        let energy = audio[i..i + 1600].iter().map(|x| x * x).sum::<i64>() as f64 / 1600.0;
        let center = (i + 800) as f64 / 16000.0;
        let candidate = (energy, (center - 1.0).abs(), center);
        if best.is_none_or(|current| candidate < current) {
            best = Some(candidate);
        }
    }
    best.filter(|item| item.0 <= (32768.0f64 * 0.01).powi(2))
        .map_or(1.0, |item| item.2)
}

fn merge(previous: Vec<Value>, words: &[Value], boundary: f64) -> Result<Vec<Value>> {
    if previous.is_empty() {
        return Ok(words.to_vec());
    }
    let mut result = Vec::new();
    for word in previous {
        if word["start"].as_f64().context("word start")? <= boundary {
            result.push(word);
        }
    }
    for word in words {
        if word["start"].as_f64().context("word start")? > boundary {
            result.push(word.clone());
        }
    }
    Ok(result)
}

fn verify_midpoint(actual: &[Value], midpoint: &[Value], id: &str) -> Result<()> {
    ensure!(
        actual.len() == midpoint.len(),
        "midpoint word count differs: {id}"
    );
    for (a, b) in actual.iter().zip(midpoint) {
        ensure!(a["word"] == b["word"], "midpoint words differ: {id}");
        let x = a["start"].as_f64().context("actual start")?;
        let y = b["start"].as_f64().context("midpoint start")?;
        ensure!((x - y).abs() < 1e-6, "midpoint start differs: {id}");
    }
    Ok(())
}

fn words_text(words: &[Value]) -> Result<String> {
    let tokens = words
        .iter()
        .map(|word| word["word"].as_str().context("word"))
        .collect::<Result<Vec<_>>>()?;
    Ok(tokens.join(" "))
}
