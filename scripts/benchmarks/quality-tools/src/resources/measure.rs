//! Fresh-cache launches, two warmups and 15 sequential REST measurements per round.
use super::{
    Options,
    proc::{Monitor, peaks, snapshot},
    samples::Input,
};
use crate::{
    measure::path_arg,
    stitch::{server::Server, system},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    net::TcpListener,
    path::Path,
    sync::LazyLock,
    thread,
    time::{Duration, Instant},
};

pub fn round(options: &Options, label: &str, index: usize, inputs: &[Input]) -> Result<Value> {
    let model = options.model_dir(label).canonicalize()?;
    let optimized = options.cache.join(format!("optimized_{index}"));
    ensure!(
        !optimized.exists(),
        "Refusing stale optimized cache: {}",
        optimized.display()
    );
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let command = command(&options.binary.canonicalize()?, &model, &optimized, port)?;
    let log = options.cache.join(format!("server_{index}_{label}.log"));
    let started = Instant::now();
    let mut process = Server::spawn(command, port, &log)?;
    let measured = measure_round(&mut process, inputs, started, &log);
    let terminated = process.terminate();
    let finished = process.finish_timeout(30);
    let mut result = measured?;
    terminated?;
    finished?;
    result["label"] = json!(label);
    result["round"] = json!(index);
    result["command"] = json!(process.command);
    Ok(result)
}

fn command(binary: &Path, model: &Path, optimized: &Path, port: u16) -> Result<Vec<String>> {
    Ok(vec![
        path_arg(binary)?,
        "--offline".to_owned(),
        "serve".to_owned(),
        "--model-dir".to_owned(),
        path_arg(model)?,
        "--model-variant".to_owned(),
        "ml_ctc".to_owned(),
        "--execution-provider".to_owned(),
        "cpu".to_owned(),
        "--pool-size".to_owned(),
        "2".to_owned(),
        "--encoder-intra-threads".to_owned(),
        "3".to_owned(),
        "--punctuation".to_owned(),
        "off".to_owned(),
        "--itn".to_owned(),
        "off".to_owned(),
        "--optimized-cache-dir".to_owned(),
        path_arg(optimized)?,
        "--port".to_owned(),
        port.to_string(),
    ])
}

fn measure_round(
    process: &mut Server,
    inputs: &[Input],
    started: Instant,
    log: &Path,
) -> Result<Value> {
    let port = process.port();
    let (health, model_info) = wait_startup(process, port, started, log)?;
    let startup_s = started.elapsed().as_secs_f64();
    let pid = process.pid()?;
    let startup_resources = snapshot(pid)?;
    for input in inputs.iter().take(2) {
        let reply = fetch(port, "/v1/transcribe", Some(&input.payload))?;
        ensure!(
            reply["text"].is_string(),
            "Warmup did not return transcription"
        );
    }
    let before = snapshot(pid)?;
    let load_before = system::loadavg()?;
    let mut monitor = Monitor::start(pid);
    let block_started = Instant::now();
    let measured = measure_inputs(pid, port, inputs)?;
    let block_s = block_started.elapsed().as_secs_f64();
    let after = snapshot(pid)?;
    let load_after = system::loadavg()?;
    let sampled = monitor.finish()?;
    let request_wall = request_wall(&measured)?;
    let cpu = cpu_s(&after)? - cpu_s(&before)?;
    Ok(
        json!({"startup_s":startup_s,"startup_resources":startup_resources,"health":health,"model_info":model_info,
        "warm_resources":before,"end_resources":after,"sampled_peak_resources":peaks(&before,&sampled)?,
        "memory_sampling_interval_s":0.2,"memory_samples":sampled.len(),"block_wall_s":block_s,
        "request_wall_s":request_wall,"server_cpu_s":cpu,"loadavg_before":load_before,"loadavg_after":load_after,"rows":measured}),
    )
}

fn measure_inputs(pid: u32, port: u16, inputs: &[Input]) -> Result<Vec<Value>> {
    let mut measured = Vec::new();
    for input in inputs {
        let before = cpu_s(&snapshot(pid)?)?;
        let tick = Instant::now();
        let reply = fetch(port, "/v1/transcribe", Some(&input.payload))?;
        let elapsed = tick.elapsed().as_secs_f64();
        let after = cpu_s(&snapshot(pid)?)?;
        ensure!(
            reply["text"].is_string(),
            "Request did not return transcription"
        );
        let mut row = input.identity.clone();
        row["wall_s"] = json!(elapsed);
        row["server_cpu_s"] = json!(after - before);
        row["rtf"] = json!(elapsed / input.duration);
        measured.push(row);
    }
    Ok(measured)
}

fn cpu_s(value: &Value) -> Result<f64> {
    value["cpu_s"].as_f64().context("CPU seconds")
}

fn wait_startup(
    process: &mut Server,
    port: u16,
    started: Instant,
    log: &Path,
) -> Result<(Value, Value)> {
    loop {
        ensure!(
            started.elapsed() < Duration::from_secs(600),
            "Server startup exceeded 600 seconds"
        );
        ensure!(!process.exited()?, "Server exited: {}", log.display());
        if let Ok(health) = fetch(port, "/health", None)
            && let Ok(model) = fetch(port, "/v1/models", None)
        {
            return Ok((health, model));
        }
        thread::sleep(Duration::from_millis(100));
    }
}

static HTTP: LazyLock<ureq::Agent> = LazyLock::new(|| {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_idle_connections(0)
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .into()
});

fn fetch(port: u16, path: &str, data: Option<&[u8]>) -> Result<Value> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let response = if let Some(data) = data {
        HTTP.post(&url)
            .header("Content-Type", "application/octet-stream")
            .header("Connection", "close")
            .send(data)?
    } else {
        HTTP.get(&url)
            .header("Content-Type", "application/octet-stream")
            .header("Connection", "close")
            .call()?
    };
    Ok(serde_json::from_reader(
        response.into_parts().1.into_reader(),
    )?)
}

fn request_wall(measured: &[Value]) -> Result<f64> {
    measured
        .iter()
        .map(|row| row["wall_s"].as_f64().context("wall time"))
        .sum()
}
