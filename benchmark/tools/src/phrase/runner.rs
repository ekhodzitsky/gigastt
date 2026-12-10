//! Coordinate an isolated cold/warm CPU run and produce only reviewed summary fields.
use super::{
    alignment,
    extract::{self, Window},
    process::{self, Engine},
};
use crate::{create_parent, server, write_json};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
    time::Duration,
};

const ARMS: [&str; 2] = ["full-cold", "full-warm"];

pub struct Args {
    pub audio: PathBuf,
    pub binary: PathBuf,
    pub model_dir: PathBuf,
    pub output: PathBuf,
    pub at: Vec<f64>,
    pub variant: String,
    pub threads: u32,
    pub timeout: f64,
}

struct Inputs {
    binary: PathBuf,
    audio: PathBuf,
    models: PathBuf,
    output: PathBuf,
    names: Vec<String>,
}

fn output_path(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    ensure!(
        !absolute
            .components()
            .any(|part| part == Component::ParentDir),
        "output path must be normalized"
    );
    ensure!(
        fs::symlink_metadata(&absolute).is_err(),
        "output already exists; choose a new directory for each run"
    );
    resolve_missing(&absolute)
}

fn resolve_missing(path: &Path) -> Result<PathBuf> {
    match path.canonicalize() {
        Ok(path) => Ok(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path.parent().context("missing output parent")?;
            let name = path.file_name().context("missing output directory name")?;
            Ok(resolve_missing(parent)?.join(name))
        }
        Err(error) => Err(error.into()),
    }
}

fn model_names(variant: &str) -> Result<Vec<String>> {
    let prefix = match variant {
        "rnnt" => "v3_rnnt",
        "e2e_rnnt" => "v3_e2e_rnnt",
        _ => anyhow::bail!("unsupported model variant"),
    };
    let vocab = if variant == "e2e_rnnt" {
        "v3_e2e_rnnt_vocab.txt"
    } else {
        "v3_vocab.txt"
    };
    Ok(vec![
        format!("{prefix}_encoder_int8.onnx"),
        format!("{prefix}_decoder.onnx"),
        format!("{prefix}_joint.onnx"),
        vocab.into(),
    ])
}

impl Inputs {
    fn new(args: &Args) -> Result<Self> {
        let binary = process::binary(&args.binary)?;
        let audio = args.audio.canonicalize()?;
        let models = args.model_dir.canonicalize()?;
        let output = output_path(&args.output)?;
        let names = model_names(&args.variant)?;
        for name in &names {
            ensure!(models.join(name).is_file(), "missing model file: {name}");
        }
        let source = extract::source(&audio)?;
        alignment::window_starts(&args.at, source.frames)?;
        Ok(Self {
            binary,
            audio,
            models,
            output,
            names,
        })
    }

    fn model_hashes(&self) -> Result<BTreeMap<String, String>> {
        self.names
            .iter()
            .map(|name| Ok((name.clone(), extract::digest(&self.models.join(name))?)))
            .collect()
    }

    fn prepare(&self, positions: &[f64]) -> Result<Vec<Window>> {
        use std::os::unix::fs::{DirBuilderExt, symlink};
        create_parent(&self.output)?;
        fs::DirBuilder::new().mode(0o700).create(&self.output)?;
        let windows = extract::extract(&self.audio, &self.output.join("windows"), positions)?;
        let private = self.output.join("models");
        fs::create_dir(&private)?;
        for name in &self.names {
            symlink(self.models.join(name), private.join(name))?;
        }
        Ok(windows)
    }
}

fn platform(machine: &str) -> String {
    if cfg!(target_os = "macos") {
        let release = server::command_text("uname", &["-r"]).unwrap_or_default();
        let cpu = server::command_text("uname", &["-p"]).unwrap_or_default();
        return format!("Darwin-{release}-{machine}-{cpu}-64bit-Mach-O");
    }
    let system = server::command_text("uname", &["-s"]).unwrap_or_default();
    let release = server::command_text("uname", &["-r"]).unwrap_or_default();
    let libc = server::command_text("getconf", &["GNU_LIBC_VERSION"])
        .unwrap_or_default()
        .replace(' ', "");
    if libc.is_empty() {
        format!("{system}-{release}-{machine}")
    } else {
        format!("{system}-{release}-{machine}-with-{libc}")
    }
}

fn provenance(input: &Inputs, args: &Args, windows: &[Window]) -> Result<Value> {
    let machine = server::command_text("uname", &["-m"]).unwrap_or_default();
    let cpus = server::command_text("getconf", &["_NPROCESSORS_ONLN"])
        .and_then(|cpus| cpus.parse::<u32>().ok());
    Ok(
        json!({"schema_version":1,"platform":platform(&machine),"machine":machine,
        "logical_cpus":cpus,"encoder_threads_requested":args.threads,
        "binary_sha256":extract::digest(&input.binary)?,"audio_sha256":extract::digest(&input.audio)?,
        "binary_version":process::version(&input.binary)?,"model_sha256":input.model_hashes()?,
        "variant":args.variant,"positions":args.at,"windows":windows,"runs":[]}),
    )
}

type Responses = BTreeMap<String, Value>;

fn window_name(window: &Window) -> &str {
    window.file.strip_suffix(".wav").unwrap_or(&window.file)
}

fn cases(input: &Inputs, windows: &[Window]) -> Vec<(String, PathBuf)> {
    let mut cases: Vec<_> = ARMS
        .iter()
        .map(|name| ((*name).into(), input.audio.clone()))
        .collect();
    cases.extend(windows.iter().map(|window| {
        (
            window_name(window).into(),
            input.output.join("windows").join(&window.file),
        )
    }));
    cases
}

fn execute(
    input: &Inputs,
    args: &Args,
    windows: &[Window],
    provenance: &mut Value,
) -> Result<Responses> {
    let private_models = input.output.join("models");
    let engine = Engine {
        binary: &input.binary,
        models: &private_models,
        variant: &args.variant,
        threads: args.threads,
        timeout: Duration::try_from_secs_f64(args.timeout)?,
    };
    let mut responses = BTreeMap::new();
    for (name, audio) in cases(input, windows) {
        println!("Running {name} (private results stay in the output directory)");
        let destination = input.output.join(format!("{name}.json"));
        let (response, record) = process::transcribe(&engine, &audio, &destination)?;
        process::verify_execution(
            &fs::read_to_string(destination.with_extension("log"))?,
            name != "full-cold",
        )?;
        provenance["runs"]
            .as_array_mut()
            .context("missing run provenance")?
            .push(json!({
                "name":name,"command":record["command"],"wall_seconds":record["wall_seconds"]
            }));
        responses.insert(name, response);
        write_json(&input.output.join("provenance.json"), &provenance)?;
    }
    Ok(responses)
}

fn verify_digests(input: &Inputs, provenance: &Value) -> Result<()> {
    ensure!(
        json!(extract::digest(&input.audio)?) == provenance["audio_sha256"]
            && json!(extract::digest(&input.binary)?) == provenance["binary_sha256"],
        "source audio or binary changed during the run"
    );
    ensure!(
        json!(input.model_hashes()?) == provenance["model_sha256"],
        "model files changed during the run"
    );
    Ok(())
}

fn compare_windows(windows: &[Window], responses: &Responses) -> Result<Vec<Value>> {
    let mut comparisons = Vec::new();
    for window in windows {
        let local = alignment::validate_words(
            responses
                .get(window_name(window))
                .context("missing window response")?,
        )?;
        let mut by_arm = serde_json::Map::new();
        for arm in ARMS {
            let full =
                alignment::validate_words(responses.get(arm).context("missing full response")?)?;
            by_arm.insert(arm.into(), alignment::compare(&full, &local, window.start)?);
        }
        comparisons.push(json!({"start":window.start,"end":window.end,"comparisons":by_arm}));
    }
    Ok(comparisons)
}

fn count(value: &Value, field: &str) -> Result<usize> {
    Ok(value
        .get(field)
        .and_then(Value::as_array)
        .context("missing comparison field")?
        .len())
}

fn summarize_windows(comparisons: &[Value]) -> Result<Vec<Value>> {
    let mut windows = Vec::new();
    for comparison in comparisons {
        let mut by_arm = serde_json::Map::new();
        for arm in ARMS {
            let detail = &comparison["comparisons"][arm];
            by_arm.insert(
                arm.into(),
                json!({
                    "text_equal":count(detail,"text_opcodes")?==0,
                    "local_token_count":count(detail,"local_tokens")?,
                    "full_token_count":count(detail,"full_tokens")?,
                    "timestamp_uncovered_count":count(detail,"local_starts_without_full_start")?
                }),
            );
        }
        windows.push(json!({"start":comparison["start"],"comparisons":by_arm}));
    }
    Ok(windows)
}

fn summary(provenance: &Value, responses: &Responses, comparisons: &[Value]) -> Result<Value> {
    // Allowlist summary fields; do not leak source paths, commands or transcript text.
    let mut report = serde_json::Map::new();
    for key in [
        "schema_version",
        "machine",
        "encoder_threads_requested",
        "binary_version",
        "binary_sha256",
        "model_sha256",
        "variant",
    ] {
        report.insert(
            key.into(),
            provenance
                .get(key)
                .context("missing provenance field")?
                .clone(),
        );
    }
    let cold = responses
        .get("full-cold")
        .context("missing cold response")?;
    let warm = responses
        .get("full-warm")
        .context("missing warm response")?;
    report.insert("complete".into(), json!(true));
    report.insert("ground_truth_available".into(), json!(false));
    report.insert("cold_warm_response_equal".into(), json!(cold == warm));
    report.insert(
        "full_word_counts".into(),
        json!({"full-cold":count(cold,"words")?,"full-warm":count(warm,"words")?}),
    );
    report.insert("windows".into(), json!(summarize_windows(comparisons)?));
    Ok(Value::Object(report))
}

pub fn run(args: &Args) -> Result<()> {
    ensure!(
        (1..=64).contains(&args.threads) && args.timeout.is_finite() && args.timeout > 0.0,
        "threads must be 1..64 and timeout must be finite and positive"
    );
    let input = Inputs::new(args)?;
    let windows = input.prepare(&args.at)?;
    let mut provenance = provenance(&input, args, &windows)?;
    write_json(&input.output.join("provenance.json"), &provenance)?;
    let responses = execute(&input, args, &windows, &mut provenance)?;
    verify_digests(&input, &provenance)?;
    let comparisons = compare_windows(&windows, &responses)?;
    write_json(&input.output.join("comparison-private.json"), &comparisons)?;
    write_json(
        &input.output.join("summary.json"),
        &summary(&provenance, &responses, &comparisons)?,
    )?;
    println!(
        "Complete. Review summary.json before sharing; all other outputs may contain private content."
    );
    Ok(())
}
