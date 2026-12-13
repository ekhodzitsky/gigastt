//! Targeted public seam reproduction with frozen source-byte and silence geometry.
use super::{ARMS, ENCODERS, delta, launcher_hash, server, sources_hash};
use crate::{
    create_output, digest, read_json,
    wav::{self, Layout, Wav},
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const DEFAULT_MANIFEST: &str = "benchmark/results/stitching/seam_reproduction_20261024/inputs.json";
const KINDS: [&str; 4] = ["full", "old", "new", "speech"];

#[derive(Parser)]
pub struct ReproduceOptions {
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub models: PathBuf,
    #[arg(long)]
    pub parts: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub manifest: Option<PathBuf>,
}

#[derive(Deserialize)]
pub struct Reproduction {
    pub id: String,
    pub part: PathBuf,
    pub part_sha256: String,
    pub source_offset_frames: usize,
    pub source_frames: usize,
    pub leading_silence_frames: usize,
    pub total_frames: usize,
    pub sample_rate: u32,
    pub channels: u16,
    pub wav_sha256: String,
}

pub fn prepare_reproduction(
    case: &Reproduction,
    parts: &Path,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let source = parts.join(&case.part);
    ensure!(
        digest(&source)? == case.part_sha256,
        "source checksum: {}",
        source.display()
    );
    let wav = Wav::read(&source)?;
    let layout = Layout {
        rate: case.sample_rate,
        channels: case.channels,
    };
    ensure!(layout == wav.layout, "unexpected audio format");
    let frame_bytes = layout.frame_bytes();
    let start = case
        .source_offset_frames
        .checked_mul(frame_bytes)
        .context("source offset")?;
    let length = case
        .source_frames
        .checked_mul(frame_bytes)
        .context("source length")?;
    let end = start.checked_add(length).context("source end")?;
    let speech = wav.data.get(start..end).context("truncated source")?;
    let data = padded(case, speech, frame_bytes)?;
    let second = layout.rate as usize * frame_bytes;
    let mut result = BTreeMap::new();
    for (key, pcm) in [
        ("full", data.as_slice()),
        ("old", &data[..data.len().min(24 * second)]),
        ("new", &data[(22 * second).min(data.len())..]),
        ("speech", speech),
    ] {
        result.insert(key.to_owned(), wav::encode(pcm, layout)?);
    }
    Ok(result)
}

fn padded(case: &Reproduction, speech: &[u8], frame_bytes: usize) -> Result<Vec<u8>> {
    let used = case
        .leading_silence_frames
        .checked_add(case.source_frames)
        .context("frame count")?;
    ensure!(case.total_frames >= used, "negative trailing silence");
    let leading = case
        .leading_silence_frames
        .checked_mul(frame_bytes)
        .context("leading silence")?;
    let total = case
        .total_frames
        .checked_mul(frame_bytes)
        .context("total bytes")?;
    let mut data = vec![0; leading];
    data.extend_from_slice(speech);
    data.resize(total, 0);
    Ok(data)
}

pub fn reproduce(root: &Path, options: ReproduceOptions) -> Result<()> {
    let manifest = options
        .manifest
        .clone()
        .unwrap_or_else(|| root.join(DEFAULT_MANIFEST));
    let baseline = options.baseline.canonicalize()?;
    let candidate = options.candidate.canonicalize()?;
    let checksum = ENCODERS[1].1;
    ensure!(
        digest(&options.models.join("v3_e2e_rnnt_encoder_int8.onnx"))? == checksum,
        "encoder checksum mismatch"
    );
    let cases: Vec<Reproduction> = read_json(&manifest)?;
    let output = create_output(&options.output)?;
    save_inputs(&options.parts, &output, &cases)?;
    let mut provenance = json!({"script_sha256":launcher_hash(root,"reproduce-seam-case")?,
        "tool_binary_sha256":digest(&std::env::current_exe()?)?,"tool_sources_sha256":sources_hash(root)?,
        "manifest_sha256":digest(&manifest)?,"encoder_sha256":checksum,"servers":{}});
    for (index, binary) in [&baseline, &candidate].into_iter().enumerate() {
        let arm = ARMS[index];
        let log = output.join(format!("{arm}.log"));
        let mut process = server::start(binary, 19886, "e2e_rnnt", (&options.models, &log))?;
        provenance["servers"][arm] =
            json!({"command":process.command,"binary_sha256":digest(binary)?});
        write_json(&output.join("provenance.json"), &provenance)?;
        measure_reproductions(&process, &output, &cases, arm)?;
        process.terminate()?;
        process.finish()?;
    }
    let summary = report(&output, &cases)?;
    write_json(&output.join("summary.json"), &summary)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn save_inputs(parts: &Path, output: &Path, cases: &[Reproduction]) -> Result<()> {
    for case in cases {
        let prepared = prepare_reproduction(case, parts)?;
        for kind in KINDS {
            let path = output.join(format!("{}-{kind}.wav", case.id));
            let bytes = prepared.get(kind).context("missing prepared audio")?;
            fs::write(&path, bytes)?;
            if kind == "full" {
                ensure!(
                    digest(&path)? == case.wav_sha256,
                    "prepared WAV checksum mismatch"
                );
            }
        }
    }
    Ok(())
}

fn measure_reproductions(
    process: &server::Server,
    output: &Path,
    cases: &[Reproduction],
    arm: &str,
) -> Result<()> {
    for case in cases {
        for kind in KINDS {
            let path = output.join(format!("{}-{kind}.wav", case.id));
            let audio = fs::read(&path)?;
            let body = process.request(&audio)?.0;
            write_json(
                &output.join(format!("{}-{arm}-{kind}.json", case.id)),
                &body,
            )?;
            if kind == "full" {
                for repeat in 0..2 {
                    let repeated = process.request(&audio)?.0;
                    write_json(
                        &output.join(format!("{}-{arm}-repeat-{repeat}.json", case.id)),
                        &repeated,
                    )?;
                    ensure!(repeated == body, "nondeterministic full response");
                }
            }
        }
        println!("{arm} {} completed", case.id);
    }
    Ok(())
}

fn report(output: &Path, cases: &[Reproduction]) -> Result<Vec<Value>> {
    let mut lines = Vec::new();
    for case in cases {
        let a: Value = read_json(&output.join(format!("{}-baseline-full.json", case.id)))?;
        let b: Value = read_json(&output.join(format!("{}-candidate-full.json", case.id)))?;
        lines.push(json!({"id":case.id,"changes":delta(&a,&b)?}));
    }
    Ok(lines)
}
