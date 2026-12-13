//! Measure warm multi-run dual constraints using the original REST protocol.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use gigastt_benchmark_tools::{
    create_parent, display, fixtures, http, repo_root, round,
    server::{self, Config, Server},
    wav, write_json,
};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Parser)]
#[command(about = "Warm multi-run dual-constraint measure for public Gigastt (ORT lean INT8).")]
struct Cli {
    #[arg(long)]
    binary: Option<String>,
    #[arg(long)]
    model_dir: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    /// Long-fixture multi-run count.
    #[arg(long, default_value_t = 3)]
    batches: usize,
    #[arg(long, default_value = "rnnt")]
    model_variant: String,
    /// Optional long fixture; default is long40s.wav beside output.
    #[arg(long)]
    long_wav: Option<PathBuf>,
}

#[derive(Serialize)]
struct Sample {
    file: String,
    audio_duration_sec: f64,
    processing_sec: f64,
    rtf: Option<f64>,
    text: String,
}

struct LongRun {
    duration: f64,
    rtfs: Vec<f64>,
    transcript: String,
}

struct Stats {
    mean: f64,
    best: f64,
    max: f64,
}

impl Stats {
    fn new(values: &[f64]) -> Result<Self> {
        ensure!(!values.is_empty(), "no RTF measurements");
        Ok(Self {
            mean: values.iter().sum::<f64>() / values.len() as f64,
            best: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        })
    }
}

fn short_samples(port: u16, paths: &[PathBuf]) -> Result<Vec<Sample>> {
    let first = paths.first().context("missing short fixtures")?;
    http::transcribe(port, &fs::read(first)?)?;
    let mut samples = Vec::new();
    for path in paths {
        let (text, wall) = http::transcribe(port, &fs::read(path)?)?;
        let duration = wav::duration(path)?;
        samples.push(Sample {
            file: path
                .file_name()
                .context("missing WAV filename")?
                .to_string_lossy()
                .into_owned(),
            audio_duration_sec: round(duration, 3),
            processing_sec: round(wall, 4),
            rtf: (duration > 0.0).then(|| round(wall / duration, 4)),
            text,
        });
    }
    Ok(samples)
}

fn long_runs(port: u16, path: &Path, batches: usize) -> Result<LongRun> {
    let data = fs::read(path)?;
    let duration = wav::duration(path)?;
    ensure!(duration > 0.0, "empty long WAV");
    http::transcribe(port, &data)?;
    let mut rtfs = Vec::with_capacity(batches);
    let mut transcript = None;
    for _ in 0..batches {
        let (text, wall) = http::transcribe(port, &data)?;
        ensure!(
            transcript.as_ref().is_none_or(|previous| previous == &text),
            "long-fixture transcript drifted across multi-run batches"
        );
        transcript = Some(text);
        rtfs.push(wall / duration);
    }
    Ok(LongRun {
        duration,
        rtfs,
        transcript: transcript.context("no long batches")?,
    })
}

#[derive(Serialize)]
struct Protocol<'a> {
    batches: usize,
    pool_size: u32,
    model_variant: &'a str,
    punctuation: &'static str,
    itn: &'static str,
    rss_sample_point: &'static str,
    primary_rtf: &'static str,
    long_fixture: &'static str,
}

#[derive(Serialize)]
struct Metrics {
    warm_rtf_long40_best: f64,
    warm_rtf_long40_mean: f64,
    warm_rtf_long40_runs: Vec<f64>,
    warm_rtf_long40_audio_s: f64,
    warm_rtf_short_fixtures_mean: f64,
    warm_rtf_short_fixtures_best: f64,
    warm_rtf_short_fixtures_max: f64,
    warm_rtf_multirun_overall_best: f64,
    warm_rtf_multirun_mean_of_means: f64,
    rss_mb_after_ready_pool1: Option<f64>,
    rss_mb_after_decode_pool1: Option<f64>,
    rss_mb_after_long_pool1: Option<f64>,
    resident_mb_pool1_footprint: Option<f64>,
    cold_start_sec_pool1: f64,
    ttfp_ms: Option<f64>,
    lean_disk_mb: f64,
    fixture_texts: Vec<String>,
    competitive_bar_rtf: f64,
    stretch_rtf_lo: f64,
    stretch_rtf_hi: f64,
    short_samples: Vec<Sample>,
    long_text_preview: String,
}

struct Memory {
    ready: Option<f64>,
    decode: Option<f64>,
    after_long: Option<f64>,
    resident: Option<f64>,
    cold: f64,
    disk: f64,
}

fn metrics(samples: Vec<Sample>, long: LongRun, memory: Memory) -> Result<Metrics> {
    let short = Stats::new(&samples.iter().filter_map(|s| s.rtf).collect::<Vec<_>>())?;
    let long_stats = Stats::new(&long.rtfs)?;
    Ok(Metrics {
        warm_rtf_long40_best: round(long_stats.best, 4),
        warm_rtf_long40_mean: round(long_stats.mean, 4),
        warm_rtf_long40_runs: long.rtfs.into_iter().map(|x| round(x, 4)).collect(),
        warm_rtf_long40_audio_s: round(long.duration, 3),
        warm_rtf_short_fixtures_mean: round(short.mean, 4),
        warm_rtf_short_fixtures_best: round(short.best, 4),
        warm_rtf_short_fixtures_max: round(short.max, 4),
        warm_rtf_multirun_overall_best: round(short.best, 4),
        warm_rtf_multirun_mean_of_means: round(short.mean, 4),
        rss_mb_after_ready_pool1: memory.ready,
        rss_mb_after_decode_pool1: memory.decode,
        rss_mb_after_long_pool1: memory.after_long,
        resident_mb_pool1_footprint: memory.resident,
        cold_start_sec_pool1: round(memory.cold, 3),
        ttfp_ms: None,
        lean_disk_mb: memory.disk,
        fixture_texts: samples.iter().map(|sample| sample.text.clone()).collect(),
        competitive_bar_rtf: 0.030,
        stretch_rtf_lo: 0.015,
        stretch_rtf_hi: 0.020,
        short_samples: samples,
        long_text_preview: long.transcript.chars().take(120).collect(),
    })
}

fn lean_disk_mb(path: &Path) -> Result<f64> {
    let mut bytes = 0u64;
    for name in [
        "v3_rnnt_encoder_int8.onnx",
        "v3_rnnt_decoder.onnx",
        "v3_rnnt_joint.onnx",
        "v3_vocab.txt",
    ] {
        match path.join(name).metadata() {
            Ok(metadata) => {
                bytes = bytes
                    .checked_add(metadata.len())
                    .context("model size overflow")?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(round(bytes as f64 / (1024.0 * 1024.0), 1))
}

fn model_root(cli: &Cli) -> Result<PathBuf> {
    if let Some(path) = &cli.model_dir {
        return Ok(path.clone());
    }
    Ok(PathBuf::from(std::env::var_os("HOME").context("HOME not set")?).join(".gigastt/models"))
}

fn measure(cli: &Cli, binary: &str, paths: &[PathBuf], long_path: &Path) -> Result<Metrics> {
    let port = server::free_port()?;
    let process = Server::start(&Config {
        binary,
        port,
        variant: &cli.model_variant,
        pool_size: 1,
        encoder_threads: None,
        model_dir: cli.model_dir.as_deref(),
    })?;
    let cold = http::wait_ready(port, Duration::from_secs(180))?;
    let ready = server::rss_mb(process.pid());
    let samples = short_samples(port, paths)?;
    // Sample memory before the long run, exactly as in the freeze protocol.
    let decode = server::rss_mb(process.pid());
    let resident = server::footprint_mb(process.pid());
    let long = long_runs(port, long_path, cli.batches)?;
    let after_long = server::rss_mb(process.pid());
    let memory = Memory {
        ready,
        decode,
        after_long,
        resident,
        cold,
        disk: lean_disk_mb(&model_root(cli)?)?,
    };
    metrics(samples, long, memory)
}

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    date_utc: String,
    product_path: &'static str,
    binary: &'a str,
    protocol: Protocol<'a>,
    metrics: Metrics,
}

fn report<'a>(cli: &'a Cli, binary: &'a str, metrics: Metrics) -> Report<'a> {
    Report {
        schema: "gigastt.dual_constraint_measure.v1",
        date_utc: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        product_path: "lean INT8 ORT rnnt (default; no permanent F32 pack)",
        binary,
        protocol: Protocol {
            batches: cli.batches,
            pool_size: 1,
            model_variant: &cli.model_variant,
            punctuation: "off",
            itn: "off",
            rss_sample_point: "after_short_fixtures_before_long",
            primary_rtf: "warm_rtf_long40_best (multi-run BEST); mean must not regress",
            long_fixture: "golos_00..04 concat x2 (~42s)",
        },
        metrics,
    }
}

fn print_result(report: &Report<'_>) -> Result<()> {
    let m = serde_json::to_value(&report.metrics)?;
    println!(
        "long40 best={} mean={}  short mean={} best={}  RSS decode={} resident={}",
        display(&m["warm_rtf_long40_best"]),
        display(&m["warm_rtf_long40_mean"]),
        display(&m["warm_rtf_short_fixtures_mean"]),
        display(&m["warm_rtf_short_fixtures_best"]),
        display(&m["rss_mb_after_decode_pool1"]),
        display(&m["resident_mb_pool1_footprint"])
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!(cli.batches > 0, "--batches must be positive");
    let root = repo_root()?;
    let binary = cli.binary.clone().unwrap_or_else(|| {
        root.join("target/release/gigastt")
            .to_string_lossy()
            .into_owned()
    });
    let paths = fixtures(&root);
    create_parent(&cli.output)?;
    let long_path = cli
        .long_wav
        .clone()
        .unwrap_or_else(|| cli.output.with_file_name("long40s.wav"));
    if !long_path.exists() {
        let duration = wav::concatenate(&paths, &long_path, 2)?;
        println!(
            "built long fixture {} ({duration:.2}s)",
            long_path.display()
        );
    }
    let metrics = measure(&cli, &binary, &paths, &long_path)?;
    let report = report(&cli, &binary, metrics);
    write_json(&cli.output, &report)?;
    print_result(&report)?;
    println!("wrote {}", cli.output.display());
    Ok(())
}
