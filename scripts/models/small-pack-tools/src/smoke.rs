//! Smoke the standalone selective-precision pack against frozen native screening.
use crate::{
    ENCODER, ENCODER_SHA, VOCAB, VOCAB_SHA,
    digest::{hash_bytes, hash_reader},
};
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const COUNT: usize = 111;

struct Sample {
    id: Value,
    condition: String,
    path: PathBuf,
    audio_sha256: String,
    expected: String,
}

struct Inputs {
    prepared: PathBuf,
    native: PathBuf,
    samples: Vec<Sample>,
}

fn field<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key].as_str().with_context(|| format!("missing {key}"))
}

fn key(row: &Value) -> Result<(String, String)> {
    Ok((
        serde_json::to_string(&row["id"])?,
        field(row, "condition")?.to_owned(),
    ))
}

fn load_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}

fn input_paths(home: &Path) -> (PathBuf, PathBuf) {
    let cache = home.join(".cache");
    (
        cache.join("gigastt-small-diagnosis/inputs/prepared.json"),
        cache.join(
            "gigastt-small-quantization/s8_channel_reduced_conv_fp32/screen/private_results.json",
        ),
    )
}

fn screen_references(screen: &Value) -> Result<BTreeMap<(String, String), String>> {
    let mut expected = BTreeMap::new();
    for row in screen["rows"].as_array().context("missing native rows")? {
        ensure!(
            expected
                .insert(key(row)?, field(row, "hypothesis")?.to_owned())
                .is_none(),
            "duplicate native screen row"
        );
    }
    Ok(expected)
}

fn load_inputs(home: &Path) -> Result<Inputs> {
    let (prepared, native) = input_paths(home);
    let source = load_json(&prepared)?;
    let screen = load_json(&native)?;
    let expected = screen_references(&screen)?;
    let mut samples = Vec::new();
    let mut seen = BTreeSet::new();
    for row in source["rows"].as_array().context("missing prepared rows")? {
        if row["variant"] != "decoded_float" {
            continue;
        }
        let identity = key(row)?;
        ensure!(seen.insert(identity.clone()), "duplicate prepared sample");
        let reference = expected
            .get(&identity)
            .context("missing native reference")?;
        samples.push(Sample {
            id: row["id"].clone(),
            condition: field(row, "condition")?.to_owned(),
            path: PathBuf::from(field(row, "path")?),
            audio_sha256: field(row, "audio_sha256")?.to_owned(),
            expected: reference.trim().to_owned(),
        });
    }
    ensure!(
        samples.len() == COUNT && expected.len() == COUNT,
        "wrong screening population"
    );
    Ok(Inputs {
        prepared,
        native,
        samples,
    })
}

fn digest_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    Ok(hash_reader(&mut file, u64::MAX)?.1)
}

fn verify_pack(pack: &Path) -> Result<()> {
    ensure!(
        !pack.join("multilingual_ctc.int8.onnx").exists(),
        "Original encoder companion must be absent"
    );
    ensure!(
        digest_file(&pack.join(ENCODER))? == ENCODER_SHA,
        "unqualified encoder"
    );
    ensure!(
        digest_file(&pack.join(VOCAB))? == VOCAB_SHA,
        "unqualified vocabulary"
    );
    Ok(())
}

struct Server {
    child: Child,
    command: Vec<String>,
    url: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_some() {
            return;
        }
        #[cfg(unix)]
        if let Some(pid) = rustix::process::Pid::from_raw(self.child.id() as i32) {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::TERM);
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if self.child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn server_command(binary: &Path, pack: &Path, port: u16) -> Result<Vec<String>> {
    Ok(vec![
        binary.canonicalize()?.to_string_lossy().into_owned(),
        "--offline".into(),
        "serve".into(),
        "--model-dir".into(),
        pack.canonicalize()?.to_string_lossy().into_owned(),
        "--model-variant".into(),
        "ml_ctc".into(),
        "--execution-provider".into(),
        "cpu".into(),
        "--pool-size".into(),
        "2".into(),
        "--encoder-intra-threads".into(),
        "3".into(),
        "--punctuation".into(),
        "off".into(),
        "--itn".into(),
        "off".into(),
        "--port".into(),
        port.to_string(),
    ])
}

fn spawn(binary: &Path, pack: &Path, output: &Path) -> Result<Server> {
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let command = server_command(binary, pack, port)?;
    let log = File::create(output.with_extension("log"))?;
    let mut process = Command::new(&command[0]);
    process
        .args(&command[1..])
        .stdout(log.try_clone()?)
        .stderr(Stdio::from(log))
        .env("RUST_LOG", "warn");
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIGASTT_") {
            process.env_remove(key);
        }
    }
    Ok(Server {
        child: process.spawn()?,
        command,
        url: format!("http://127.0.0.1:{port}"),
    })
}

fn ready(client: &Client, server: &mut Server) -> Result<(Value, Value)> {
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        ensure!(
            server.child.try_wait()?.is_none(),
            "Standalone startup failed"
        );
        let health = client
            .get(format!("{}/health", server.url))
            .timeout(Duration::from_secs(3))
            .send()
            .and_then(|response| response.error_for_status())
            .and_then(|response| response.json::<Value>());
        let models = client
            .get(format!("{}/v1/models", server.url))
            .timeout(Duration::from_secs(3))
            .send()
            .and_then(|response| response.error_for_status())
            .and_then(|response| response.json::<Value>());
        if let (Ok(health), Ok(models)) = (health, models) {
            ensure!(
                health["variant"] == "ml_ctc"
                    && health["punctuation"] == false
                    && health["itn"] == false,
                "unexpected health contract"
            );
            ensure!(
                models["pool_size"] == 2 && models["execution_provider"] == "cpu",
                "unexpected model contract"
            );
            return Ok((health, models));
        }
        ensure!(Instant::now() < deadline, "Standalone readiness timed out");
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn receipt(sample: &Sample, actual: &str) -> Value {
    let actual = actual.trim();
    json!({"id":sample.id,"condition":sample.condition,"audio_sha256":sample.audio_sha256,
        "hypothesis_sha256":hash_bytes(actual.as_bytes()),"expected_hypothesis_sha256":hash_bytes(sample.expected.as_bytes()),
        "match":actual==sample.expected})
}

fn request(client: &Client, url: &str, sample: &Sample) -> Result<Value> {
    ensure!(
        digest_file(&sample.path)? == sample.audio_sha256,
        "audio SHA-256 mismatch"
    );
    let result: Value = client
        .post(format!("{url}/v1/transcribe"))
        .header("Content-Type", "application/octet-stream")
        .body(fs::read(&sample.path)?)
        .send()?
        .error_for_status()?
        .json()?;
    Ok(receipt(sample, field(&result, "text")?))
}

fn measure(client: &Client, url: &str, samples: &[Sample]) -> Result<Vec<Value>> {
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..2)
            .map(|offset| {
                scope.spawn(move || {
                    let mut rows = Vec::new();
                    for index in (offset..samples.len()).step_by(2) {
                        rows.push((index, request(client, url, &samples[index])?));
                    }
                    Ok::<_, anyhow::Error>(rows)
                })
            })
            .collect();
        let mut rows = Vec::new();
        for worker in workers {
            rows.extend(
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("smoke worker panicked"))??,
            );
        }
        rows.sort_by_key(|(index, _)| *index);
        Ok(rows.into_iter().map(|(_, row)| row).collect())
    })
}

fn pack_files(pack: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(pack)? {
        let path = entry?.path();
        if path.is_file() {
            files.insert(
                path.file_name()
                    .context("missing pack filename")?
                    .to_string_lossy()
                    .into_owned(),
                digest_file(&path)?,
            );
        }
    }
    Ok(files)
}

pub fn run(binary: &Path, pack: &Path, output: &Path) -> Result<()> {
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    let inputs = load_inputs(&home)?;
    verify_pack(pack)?;
    fs::create_dir_all(
        output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let client = Client::builder()
        .timeout(Duration::from_secs(300))
        .no_proxy()
        .build()?;
    let mut server = spawn(binary, pack, output)?;
    let (health, models) = ready(&client, &mut server)?;
    let rows = measure(&client, &server.url, &inputs.samples)?;
    let matches = rows.iter().filter(|row| row["match"] == true).count();
    let command = server.command.clone();
    drop(server);
    let result = json!({"completed":true,"binary_sha256":digest_file(binary)?,
        "script_sha256":hash_bytes(include_bytes!("smoke.rs")),"tool_binary_sha256":digest_file(&std::env::current_exe()?)?,
        "pack_files":pack_files(pack)?,"prepared_sha256":digest_file(&inputs.prepared)?,"native_private_sha256":digest_file(&inputs.native)?,
        "command":command,"health":health,"models":models,"n":rows.len(),"exact_matches":matches,
        "original_companion_present":false,"rows":rows});
    fs::write(
        output,
        format!("{}\n", serde_json::to_string_pretty(&result)?),
    )?;
    ensure!(
        matches == COUNT,
        "standalone native transcript parity failed"
    );
    println!("Standalone startup and111/111 native transcript parity PASS");
    Ok(())
}

#[cfg(test)]
mod tests;
