//! Run (Linux only) or summarize the opt-in sidecar-contention research protocol.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use gigastt_benchmark_gates::{
    read_json,
    sidecar::{Raw, Summary, summarize},
    write_json,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const CASES: &[&str] = &["none", "vad", "punctuation", "speaker", "all"];
const MODEL_NAMES: &[&str] = &[
    "v3_rnnt_encoder_int8.onnx",
    "v3_rnnt_decoder.onnx",
    "v3_rnnt_joint.onnx",
    "v3_vocab.txt",
    "punct/rupunct_small_int8.onnx",
    "punct/tokenizer.json",
    "punct/config.json",
    "vad/silero_vad.onnx",
    "wespeaker_resnet34.onnx",
];
const SOURCE_FILES: &[&str] = &[
    "crates/gigastt-core/src/sidecar_probe.rs",
    "crates/gigastt-core/src/sidecar_probe/experiment.rs",
    "crates/gigastt-core/src/vad/silero.rs",
    "crates/gigastt-core/src/punctuation/mod.rs",
    "crates/gigastt-core/src/inference/diarization.rs",
];

#[derive(Parser)]
#[command(about = "Opt-in sidecar contention research; uses already installed model files.")]
struct Cli {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, num_args = 1.., default_values = CASES, value_parser = clap::builder::PossibleValuesParser::new(CASES))]
    cases: Vec<String>,
    #[arg(long, num_args = 1.., default_values = ["1", "2", "4"], value_parser = ["1", "2", "4"])]
    pools: Vec<String>,
    #[arg(long)]
    summarize_only: bool,
}

#[derive(Serialize)]
struct Provenance {
    fixtures_sha256: BTreeMap<String, String>,
    source_sha256: BTreeMap<String, String>,
    base_commit: String,
    platform: String,
    rustc: String,
    profile: &'static str,
    cpu_ticks_per_second: u64,
    models_sha256: BTreeMap<String, String>,
}

fn sha256(path: &Path) -> Result<String> {
    let mut reader =
        BufReader::new(fs::File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn hashes(root: &Path, names: &[&str]) -> Result<BTreeMap<String, String>> {
    names
        .iter()
        .map(|name| Ok(((*name).into(), sha256(&root.join(name))?)))
        .collect()
}

fn command_text(root: &Path, name: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(name)
        .args(args)
        .current_dir(root)
        .output()
        .with_context(|| format!("run {name}"))?;
    ensure!(output.status.success(), "{name} failed");
    Ok(String::from_utf8(output.stdout)?.trim().into())
}

fn platform(root: &Path) -> Result<String> {
    let system = command_text(root, "uname", &["-s"])?;
    let release = command_text(root, "uname", &["-r"])?;
    let machine = command_text(root, "uname", &["-m"])?;
    let libc = command_text(root, "getconf", &["GNU_LIBC_VERSION"]).unwrap_or_default();
    let mut description = format!("{system}-{release}-{machine}");
    if !libc.is_empty() {
        description.push_str("-with-");
        description.push_str(&libc.replace(' ', ""));
    }
    Ok(description)
}

fn provenance(root: &Path) -> Result<Provenance> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    let model_dir = PathBuf::from(home).join(".gigastt/models");
    let fixtures: Vec<String> = (0..3)
        .map(|i| format!("crates/gigastt/tests/fixtures/golos_{i:02}.wav"))
        .collect();
    let names: Vec<&str> = fixtures.iter().map(String::as_str).collect();
    let tick_rate = command_text(root, "getconf", &["CLK_TCK"])?
        .parse()
        .context("invalid CPU tick rate")?;
    Ok(Provenance {
        fixtures_sha256: hashes(root, &names)?,
        source_sha256: hashes(root, SOURCE_FILES)?,
        base_commit: command_text(root, "git", &["rev-parse", "HEAD"])?,
        platform: platform(root)?,
        rustc: command_text(root, "rustc", &["--version"])?,
        profile: "debug",
        cpu_ticks_per_second: tick_rate,
        models_sha256: hashes(&model_dir, MODEL_NAMES)?,
    })
}

fn run_case(root: &Path, output: &Path, case: &str, pool: &str) -> Result<()> {
    let name = format!("{case}-p{pool}");
    println!("Running {name}");
    std::io::stdout().flush()?;
    let temporary = tempfile::tempdir_in(output)?;
    let json_path = temporary.path().join("probe.json");
    let log = fs::File::create(output.join(format!("{name}.log")))?;
    let status = Command::new("cargo")
        .args([
            "test",
            "-p",
            "gigastt-core",
            "--lib",
            "benchmark_sidecar_contention",
            "--",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .current_dir(root)
        .env("GIGASTT_SIDECAR_PROBE", &json_path)
        .env("GIGASTT_SIDECAR_CASE", case)
        .env("GIGASTT_SIDECAR_POOL", pool)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .status()?;
    ensure!(status.success(), "probe {name} failed; see log");
    ensure!(json_path.is_file(), "probe {name} did not write its result");
    fs::rename(json_path, output.join(format!("{name}.json")))?;
    Ok(())
}

#[derive(Deserialize)]
struct RecordedProvenance {
    cpu_ticks_per_second: u64,
}

fn summarize_folder(output: &Path) -> Result<BTreeMap<String, Summary>> {
    let provenance: RecordedProvenance = read_json(&output.join("provenance.json"))?;
    let mut summaries = BTreeMap::new();
    for entry in fs::read_dir(output)? {
        let path = entry?.path();
        let Some(name) = path.file_stem().and_then(|name| name.to_str()) else {
            continue;
        };
        if path.extension().is_some_and(|ext| ext == "json")
            && ["-p1", "-p2", "-p4"]
                .iter()
                .any(|suffix| name.ends_with(suffix))
        {
            let raw: Raw = read_json(&path)?;
            summaries.insert(
                name.to_owned(),
                summarize(&raw, provenance.cpu_ticks_per_second)?,
            );
        }
    }
    Ok(summaries)
}

fn run(cli: Cli) -> Result<()> {
    fs::create_dir_all(&cli.output)?;
    let output = cli.output.canonicalize()?;
    if !cli.summarize_only {
        ensure!(
            cfg!(target_os = "linux"),
            "sidecar contention measurements require Linux; use --summarize-only elsewhere"
        );
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()?;
        write_json(&output.join("provenance.json"), &provenance(&root)?)?;
        for case in cli.cases {
            for pool in &cli.pools {
                run_case(&root, &output, &case, pool)?;
            }
        }
    }
    let summaries = summarize_folder(&output)?;
    write_json(&output.join("summary.json"), &summaries)?;
    println!("{}", serde_json::to_string_pretty(&summaries)?);
    Ok(())
}

fn main() -> Result<()> {
    run(Cli::parse())
}
