//! Measure both heads on complete frozen Golos slice, retaining each transcript.
use super::{Manifest, Sample, scores};
use crate::{
    SHORT_MANIFEST, create_output, digest,
    measure::{self, path_arg},
    read_json,
    wav::Wav,
    write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    pub binary: PathBuf,
    #[arg(long)]
    pub models: PathBuf,
    #[arg(long)]
    pub audio: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
}

struct Job {
    root: PathBuf,
    options: Options,
    output: PathBuf,
    input: PathBuf,
    binary: PathBuf,
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    let manifest_path = root.join(SHORT_MANIFEST);
    let manifest: Manifest = read_json(&manifest_path)?;
    let samples: Vec<_> = manifest
        .samples
        .iter()
        .filter(|s| !crate::normalize::is_blank(&s.reference))
        .collect();
    ensure!(!samples.is_empty(), "empty evaluation corpus");
    let output = create_output(&options.output)?;
    let binary = options.binary.canonicalize()?;
    let input = output.join("input");
    fs::create_dir(&input)?;
    let job = Job {
        root: root.to_owned(),
        options,
        output,
        input,
        binary,
    };
    let mut report = job.initial_report(&manifest_path, &samples, manifest.samples.len())?;
    for head in ["rnnt", "e2e_rnnt"] {
        for arm in ["baseline", "candidate"] {
            let pack = job.options.models.canonicalize()?.join(arm).join(head);
            report["models"][head][arm] =
                measure::model_fingerprint(&pack, &measure::model_names(head))?;
            let result = job.measure_arm(&pack, &samples, (head, arm))?;
            println!(
                "{head} {arm} {} {}",
                result["errors"], result["reference_words"]
            );
            report["results"][head][arm] = result;
            write_json(&job.output.join("report.json"), &report)?;
        }
    }
    Ok(())
}

impl Job {
    fn initial_report(
        &self,
        manifest: &Path,
        samples: &[&Sample],
        nominal: usize,
    ) -> Result<Value> {
        let commit = measure::command_output(
            Command::new("git")
                .args(["rev-parse", "HEAD"])
                .current_dir(&self.root),
        )?;
        let mut audio = serde_json::Map::new();
        let mut seconds = 0.0;
        for sample in samples {
            let source = self.options.audio.join(&sample.filename);
            let name = sample.filename.to_str().context("sample path")?.to_owned();
            ensure!(
                audio.insert(name, json!(digest(&source)?)).is_none(),
                "duplicate audio filename"
            );
            let destination = self.input.join(source.file_name().context("audio name")?);
            if fs::hard_link(&source, &destination).is_err() {
                ensure!(!destination.exists(), "duplicate input basename");
                fs::copy(&source, &destination)?;
            }
            seconds += Wav::read(&source)?.seconds();
        }
        Ok(json!({
            "schema":1, "wer_unit":"fraction", "binary_sha256":digest(&self.binary)?,
            "manifest_sha256":digest(manifest)?, "platform":measure::platform()?,
            "measurement_commit":commit, "audio_sha256":audio, "audio_seconds":seconds,
            "samples":samples.len(), "nominal_samples":nominal, "skipped_empty_references":nominal-samples.len(),
            "encoder_threads":6,"pool_size":1,"models":{},"results":{},
        }))
    }

    fn measure_arm(&self, pack: &Path, samples: &[&Sample], labels: (&str, &str)) -> Result<Value> {
        let (head, arm) = labels;
        let stem = self.output.join(format!("{head}-{arm}"));
        fs::create_dir(&stem)?;
        let arguments = vec![
            "transcribe-batch".to_owned(),
            path_arg(&self.input)?,
            path_arg(&stem)?,
            "--model-dir".to_owned(),
            path_arg(pack)?,
            "--model-variant".to_owned(),
            head.to_owned(),
            "--offline".to_owned(),
            "--punctuation".to_owned(),
            "off".to_owned(),
            "--itn".to_owned(),
            "off".to_owned(),
            "--pool-size".to_owned(),
            "1".to_owned(),
            "--encoder-intra-threads".to_owned(),
            "6".to_owned(),
            "--format".to_owned(),
            "json".to_owned(),
        ];
        let timing = measure::timed(&self.binary, &arguments, &stem, 1800)?;
        let mut details = Vec::new();
        for sample in samples {
            let path = stem.join(sample.filename.with_extension("json"));
            let transcript: Value = read_json(&path)?;
            let text = transcript["text"].as_str().context("transcript text")?;
            details.push(row(sample, text)?);
        }
        let mut result = aggregate(&details)?;
        result["wall_seconds"] = json!(timing.wall_seconds);
        result["peak_rss_kib"] = json!(timing.peak_rss_kib);
        result["details"] = json!(details);
        Ok(result)
    }
}

fn row(sample: &Sample, text: &str) -> Result<Value> {
    let (errors, words) = scores(&sample.reference, text, false)?;
    let (raw_errors, raw_words) = scores(&sample.reference, text, true)?;
    Ok(
        json!({"file":sample.filename,"text":text,"errors":errors,"reference_words":words,
               "raw_errors":raw_errors,"raw_reference_words":raw_words}),
    )
}

fn aggregate(details: &[Value]) -> Result<Value> {
    let mut result = json!({});
    for prefix in ["", "raw_"] {
        let errors_key = format!("{prefix}errors");
        let words_key = format!("{prefix}reference_words");
        let errors = details
            .iter()
            .map(|row| row[&errors_key].as_u64().context("errors"))
            .sum::<Result<u64>>()?;
        let words = details
            .iter()
            .map(|row| row[&words_key].as_u64().context("words"))
            .sum::<Result<u64>>()?;
        ensure!(words > 0, "empty reference after normalization");
        result[errors_key] = json!(errors);
        result[words_key] = json!(words);
        result[format!("{prefix}wer")] = json!(errors as f64 / words as f64);
    }
    Ok(result)
}
