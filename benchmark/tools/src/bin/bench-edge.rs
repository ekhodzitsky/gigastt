//! Measure edge startup, RSS, REST latency and optional WebSocket TTFP.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use gigastt_benchmark_tools::{
    display, fixtures, http, repo_root, round,
    server::{self, Config, Server},
    ttfp, wav, write_json,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

#[derive(Parser)]
#[command(about = "Edge / Pi RTF + footprint + TTFP harness")]
struct Cli {
    #[arg(long)]
    binary: Option<String>,
    #[arg(long, default_value = "rnnt")]
    variants: String,
    #[arg(long, default_value_t = 1)]
    pool_size: u32,
    #[arg(long)]
    encoder_intra_threads: Option<u32>,
    #[arg(long)]
    model_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 9877)]
    port: u16,
    #[arg(long, default_value = "unknown", value_parser = ["microSD", "usb-ssd", "nvme", "unknown"])]
    storage_label: String,
    #[arg(long)]
    wavs: Option<String>,
    #[arg(long)]
    stream_wav: Option<PathBuf>,
    #[arg(long)]
    skip_ttfp: bool,
    #[arg(long)]
    output: Option<PathBuf>,
}

fn host_metadata(storage: &str) -> Value {
    let uname = |flag| server::command_text("uname", &[flag]).unwrap_or_default();
    let cpus =
        server::command_text("getconf", &["_NPROCESSORS_ONLN"]).and_then(|x| x.parse::<u32>().ok());
    let processor = uname("-p");
    let mut host = json!({
        "system": uname("-s"), "node": uname("-n"), "release": uname("-r"),
        "machine": uname("-m"), "processor": if processor=="unknown" {""} else {&processor},
        "python": null, "rustc": server::command_text("rustc", &["--version"]),
        "storage_label": storage, "cpu_count_logical": cpus
    });
    for path in [
        "/proc/device-tree/model",
        "/sys/firmware/devicetree/base/model",
    ] {
        if let Ok(bytes) = fs::read(path) {
            let model = String::from_utf8_lossy(&bytes)
                .replace('\0', "")
                .trim()
                .to_owned();
            if !model.is_empty() {
                host["device_tree_model"] = json!(model);
                break;
            }
        }
    }
    if let Some(memory) = total_memory() {
        host["mem_total_mb"] = json!(memory);
    }
    host
}

fn total_memory() -> Option<f64> {
    if let Ok(info) = fs::read_to_string("/proc/meminfo")
        && let Some(kib) = info
            .lines()
            .find(|line| line.starts_with("MemTotal:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|part| part.parse::<u64>().ok())
    {
        return Some(round(kib as f64 / 1024.0, 1));
    }
    if cfg!(target_os = "macos") {
        let bytes: u64 = server::command_text("sysctl", &["-n", "hw.memsize"])?
            .parse()
            .ok()?;
        return Some(round(bytes as f64 / (1024.0 * 1024.0), 1));
    }
    None
}

fn find_binary(root: &Path, explicit: Option<&str>) -> Result<String> {
    let mut choices = Vec::new();
    if let Some(value) = explicit {
        choices.push(value.to_owned());
    }
    choices.push(
        root.join("target/release/gigastt")
            .to_string_lossy()
            .into_owned(),
    );
    if let Some(binary) = server::command_text("which", &["gigastt"]) {
        choices.push(binary);
    }
    choices
        .into_iter()
        .find(|binary| server::command_text(binary, &["--version"]).is_some())
        .context("gigastt binary not found. Pass --binary or build target/release/gigastt.")
}

struct Fixtures {
    wavs: Vec<PathBuf>,
    stream: PathBuf,
    skip_ttfp: bool,
}

impl Fixtures {
    fn new(cli: &Cli, root: &Path) -> Result<Self> {
        let wavs = cli
            .wavs
            .as_ref()
            .filter(|paths| !paths.is_empty())
            .map(|paths| paths.split(',').map(PathBuf::from).collect())
            .unwrap_or_else(|| fixtures(root));
        ensure!(!wavs.is_empty(), "missing WAV fixtures");
        for path in &wavs {
            ensure!(path.is_file(), "WAV not found: {}", path.display());
        }
        let stream = cli
            .stream_wav
            .clone()
            .unwrap_or_else(|| root.join("crates/gigastt/tests/fixtures/golos_00.wav"));
        ensure!(
            cli.skip_ttfp || stream.is_file(),
            "stream WAV not found: {}",
            stream.display()
        );
        Ok(Self {
            wavs,
            stream,
            skip_ttfp: cli.skip_ttfp,
        })
    }
}

fn sample(port: u16, path: &Path) -> Result<Value> {
    let (text, elapsed) = http::transcribe(port, &fs::read(path)?)?;
    let duration = wav::duration(path)?;
    Ok(json!({
        "file": path.file_name().context("missing WAV filename")?.to_string_lossy(),
        "audio_duration_sec": round(duration, 3),
        "processing_sec": round(elapsed, 3),
        "rtf": (duration > 0.0).then(|| round(elapsed / duration, 4)),
        "text_preview": text.chars().take(80).collect::<String>(),
    }))
}

fn short_samples(port: u16, paths: &[PathBuf], result: &mut Value) -> Result<()> {
    if let Err(error) = fs::read(&paths[0])
        .map_err(anyhow::Error::from)
        .and_then(|data| http::transcribe(port, &data))
    {
        let message = format!("{error:#}");
        result["warmup_error"] = json!(message);
        println!("  warmup failed: {message}");
    }
    let mut samples = Vec::new();
    for path in paths {
        let name = path
            .file_name()
            .context("missing WAV filename")?
            .to_string_lossy();
        match sample(port, path) {
            Ok(row) => {
                println!(
                    "  {name}: RTF={}  ({}s / {}s audio)",
                    display(&row["rtf"]),
                    display(&row["processing_sec"]),
                    display(&row["audio_duration_sec"])
                );
                samples.push(row);
            }
            Err(error) => {
                let message = format!("{error:#}");
                println!("  {name}: ERROR {message}");
                samples.push(json!({"file": name, "error": message}));
            }
        }
        io::stdout().flush()?;
    }
    result["samples"] = json!(&samples);
    rtf_stats(&samples, result);
    Ok(())
}

fn rtf_stats(samples: &[Value], result: &mut Value) {
    let rtfs: Vec<_> = samples
        .iter()
        .filter_map(|row| row["rtf"].as_f64())
        .collect();
    if let Some(first) = rtfs.first().copied() {
        result["rtf_mean"] = json!(round(rtfs.iter().sum::<f64>() / rtfs.len() as f64, 4));
        result["rtf_min"] = json!(round(rtfs.iter().copied().fold(first, f64::min), 4));
        result["rtf_max"] = json!(round(rtfs.iter().copied().fold(first, f64::max), 4));
        println!(
            "  RTF mean={}  min={} max={}",
            display(&result["rtf_mean"]),
            display(&result["rtf_min"]),
            display(&result["rtf_max"])
        );
    }
}

fn tail(text: &str, count: usize) -> String {
    text.chars()
        .rev()
        .take(count)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn measure_variant(config: &Config<'_>, fixtures: &Fixtures) -> Result<Value> {
    println!(
        "\n=== variant={} pool_size={} ===",
        config.variant, config.pool_size
    );
    io::stdout().flush()?;
    let mut result = json!({"model_variant":config.variant,"pool_size":config.pool_size,
        "encoder_intra_threads":config.encoder_threads,"binary":config.binary});
    let mut process = Server::start(config)?;
    let cold = match http::wait_ready(config.port, Duration::from_secs(180)) {
        Ok(seconds) => seconds,
        Err(error) => {
            let message = format!("{error:#}");
            let stderr = process.stop()?;
            result["error"] = json!(message);
            result["server_stderr_tail"] = json!(tail(&stderr, 2000));
            println!("  FAIL ready: {message}");
            if !stderr.is_empty() {
                println!("  stderr tail:\n{}", tail(&stderr, 500));
            }
            return Ok(result);
        }
    };
    result["cold_start_sec"] = json!(round(cold, 3));
    result["rss_mb_after_ready"] = json!(server::edge_rss_mb(process.pid()));
    println!(
        "  cold-start {}s  RSS@ready {} MiB",
        display(&result["cold_start_sec"]),
        display(&result["rss_mb_after_ready"])
    );
    short_samples(config.port, &fixtures.wavs, &mut result)?;
    result["rss_mb_after_decode"] = json!(server::edge_rss_mb(process.pid()));
    println!(
        "  RSS@decode {} MiB",
        display(&result["rss_mb_after_decode"])
    );
    capture_ttfp(config.port, fixtures, &mut result)?;
    Ok(result)
}

fn capture_ttfp(port: u16, fixtures: &Fixtures, result: &mut Value) -> Result<()> {
    if fixtures.skip_ttfp {
        result["ttfp"] = json!({"skipped":true});
    } else {
        println!("  measuring TTFP (WS, real-time paced)…");
        io::stdout().flush()?;
        result["ttfp"] = ttfp::measure(port, &fixtures.stream)?;
        println!("  TTFP: {}", result["ttfp"]);
    }
    Ok(())
}

fn runs(cli: &Cli, binary: &str, fixtures: &Fixtures) -> Result<Vec<Value>> {
    let variants = cli
        .variants
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty());
    let mut result = Vec::new();
    for (index, variant) in variants.enumerate() {
        let port = cli
            .port
            .checked_add(u16::try_from(index)?)
            .context("port overflow")?;
        let config = Config {
            binary,
            port,
            variant,
            pool_size: cli.pool_size,
            encoder_threads: cli.encoder_intra_threads,
            model_dir: cli.model_dir.as_deref(),
        };
        result.push(measure_variant(&config, fixtures)?);
    }
    Ok(result)
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    let root = repo_root()?;
    let binary = find_binary(&root, cli.binary.as_deref())?;
    let mut host = host_metadata(&cli.storage_label);
    host["gigastt_version"] =
        json!(server::command_text(&binary, &["--version"]).unwrap_or_else(|| "unknown".into()));
    host["binary"] = json!(binary);
    let fixtures = Fixtures::new(&cli, &root)?;
    println!("Host: {}", serde_json::to_string_pretty(&host)?);
    let runs = runs(&cli, &binary, &fixtures)?;
    let failed = !runs.is_empty() && runs.iter().all(|run| run.get("error").is_some());
    let payload = json!({"schema":"gigastt.edge_bench.v1", "protocol":"docs/edge-raspberry-pi-roadmap.md", "host":host,"runs":runs});
    let output = cli
        .output
        .unwrap_or_else(|| root.join("benchmark/results_edge.json"));
    write_json(&output, &payload)?;
    println!("\nWrote {}", output.display());
    Ok(if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::from(1)
        }
    }
}
