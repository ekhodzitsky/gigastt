//! Measure cold and two warm serial transcriptions per frozen case/model arm.
use crate::{
    LONG_MANIFEST, RELEASE,
    alignment::score,
    checked_audio, create_output, digest,
    measure::{self, path_arg},
    prepare::Manifest,
    quality::compare,
    read_json, write_json,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
};

#[derive(Parser)]
pub struct Options {
    #[arg(long)]
    pub binary: PathBuf,
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub audio: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long, value_parser = ["rnnt", "e2e_rnnt"])]
    pub head: String,
}

struct Job {
    options: Options,
    output: PathBuf,
    binary: PathBuf,
    names: [String; 4],
}

pub fn run(root: &Path, options: Options) -> Result<bool> {
    let output = create_output(&options.output)?;
    let binary = options.binary.canonicalize()?;
    let manifest_path = root.join(LONG_MANIFEST);
    let manifest: Manifest = read_json(&manifest_path)?;
    let names = measure::model_names(&options.head);
    let job = Job {
        options,
        output,
        binary,
        names,
    };
    let mut report = job.report(&manifest_path)?;
    for sample in &manifest.samples {
        job.measure_case(sample, &mut report)?;
    }
    let release = read_json(&root.join(RELEASE))?;
    let failures = compare(&report, &release)?;
    report["failures"] = json!(failures);
    write_json(&job.output.join("report.json"), &report)?;
    Ok(!failures.is_empty())
}

impl Job {
    fn source(&self, label: &str) -> &Path {
        if label == "baseline" {
            &self.options.baseline
        } else {
            &self.options.candidate
        }
    }

    fn report(&self, manifest: &Path) -> Result<Value> {
        let baseline = measure::model_fingerprint(&self.options.baseline, &self.names)?;
        let candidate = measure::model_fingerprint(&self.options.candidate, &self.names)?;
        for name in &self.names[1..] {
            ensure!(
                baseline["files"][name] == candidate["files"][name],
                "decoder, joiner and vocabulary must match"
            );
        }
        Ok(json!({
            "schema": 1, "head": self.options.head, "binary_sha256": digest(&self.binary)?,
            "manifest_sha256": digest(manifest)?, "models": { "baseline": baseline, "candidate": candidate },
            "platform": measure::platform()?, "cpu": fs::read_to_string("/proc/cpuinfo")?,
            "encoder_threads": 6, "cases": [],
        }))
    }

    fn measure_case(&self, sample: &crate::prepare::Sample, report: &mut Value) -> Result<()> {
        let audio = self.options.audio.join(&sample.file);
        checked_audio(&audio, &sample.sha256)?;
        let baseline = self.make_pack(&sample.id, "baseline")?;
        let candidate = self.make_pack(&sample.id, "candidate")?;
        let case =
            json!({"id":sample.id, "audio_sha256":sample.sha256,"baseline":[],"candidate":[]});
        report["cases"]
            .as_array_mut()
            .context("invalid report cases")?
            .push(case);
        for repeat in 0..3 {
            let mut order = [("baseline", &baseline), ("candidate", &candidate)];
            if repeat % 2 != 0 {
                order.reverse();
            }
            for (label, pack) in order {
                let result = self.measure(sample, pack, (label, repeat))?;
                let case = report["cases"]
                    .as_array_mut()
                    .and_then(|cases| cases.last_mut())
                    .context("missing case")?;
                case[label]
                    .as_array_mut()
                    .context("invalid arm")?
                    .push(result.clone());
                write_json(&self.output.join("report.json"), report)?;
                println!("{} {label} {repeat} {result}", sample.id);
            }
        }
        Ok(())
    }

    fn make_pack(&self, sample: &str, label: &str) -> Result<Pack> {
        let path = measure::pack_paths(&self.output, sample, label);
        fs::create_dir(&path)?;
        let pack = Pack(path);
        for name in &self.names {
            symlink(
                self.source(label).join(name).canonicalize()?,
                pack.0.join(name),
            )?;
        }
        Ok(pack)
    }

    fn measure(
        &self,
        sample: &crate::prepare::Sample,
        pack: &Pack,
        arm: (&str, usize),
    ) -> Result<Value> {
        let (label, repeat) = arm;
        let audio = self.options.audio.join(&sample.file);
        let stem = self.output.join(format!("{}-{label}-{repeat}", sample.id));
        let target = stem.with_extension("json");
        let arguments = self.arguments(&audio, pack, &target)?;
        let timing = measure::timed(&self.binary, &arguments, &stem, 300)?;
        let transcript: Value = read_json(&target)?;
        let scored = score(
            &sample.reference,
            transcript["text"].as_str().context("transcript text")?,
        )?;
        let mut result = serde_json::to_value(scored)?;
        result["wall_seconds"] = json!(timing.wall_seconds);
        result["peak_rss_kib"] = json!(timing.peak_rss_kib);
        result["transcript_sha256"] = json!(digest(&target)?);
        Ok(result)
    }

    fn arguments(&self, audio: &Path, pack: &Pack, target: &Path) -> Result<Vec<String>> {
        Ok(vec![
            "transcribe".to_owned(),
            path_arg(&audio.canonicalize()?)?,
            "--offline".to_owned(),
            "--model-dir".to_owned(),
            path_arg(&pack.0)?,
            "--model-variant".to_owned(),
            self.options.head.clone(),
            "--punctuation".to_owned(),
            "off".to_owned(),
            "--itn".to_owned(),
            "off".to_owned(),
            "--encoder-intra-threads".to_owned(),
            "6".to_owned(),
            "--file-window-concurrency".to_owned(),
            "1".to_owned(),
            "--format".to_owned(),
            "json".to_owned(),
            "--output".to_owned(),
            path_arg(target)?,
        ])
    }
}

struct Pack(PathBuf);
impl Drop for Pack {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
