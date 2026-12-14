//! Paired immutable revision builds and pinned physical Linux CPU measurements.

mod report;
mod samples;
pub mod worktrees;

use crate::{
    Config, HEADS, SIDES, assets,
    build::{self, BuildRequest, Built},
    digest, object, quality, resolve_path, string,
};
use anyhow::{Context, Result, ensure};
use report::Report;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use worktrees::{Worktrees, with_worktrees};

pub struct Args {
    pub base: String,
    pub head: Option<String>,
    pub candidate: String,
    pub output: PathBuf,
    pub target_dir: PathBuf,
}

struct Experiment<'a> {
    config: &'a Config,
    head: Option<&'a str>,
    output: &'a Path,
    temporary: &'a Path,
    models: PathBuf,
    audio: PathBuf,
    target_dir: &'a Path,
    harness: &'a [u8],
}

impl Experiment<'_> {
    fn prepare(&self, report: &mut Report) -> Result<()> {
        fs::create_dir(&self.models)?;
        assets::prepare_assets(
            self.config,
            &self.models,
            &self.audio,
            assets::configured_model_source().as_deref(),
        )?;
        report.data["audio_sha256"] = assets::audio_hashes(&self.audio)?;
        Ok(())
    }

    fn build_pair(
        &self,
        report: &mut Report,
        trees: &mut Worktrees<'_>,
    ) -> Result<BTreeMap<String, Built>> {
        let paths = SIDES.map(|side| self.temporary.join(side));
        for (side, tree) in SIDES.into_iter().zip(&paths) {
            let revision = string(&report.data["revisions"], side)?;
            trees.add(tree, revision)?;
            build::install_probe(&self.config.root, tree, revision, self.harness)?;
        }
        let results = gigastt_revision_tools::pair::parallel(|index| {
            let side = SIDES[index];
            BuildRequest {
                config: self.config,
                tree: &paths[index],
                target_dir: self.target_dir,
                output: self.output,
                temporary: self.temporary,
                side,
                revision: string(&report.data["revisions"], side)?,
                harness_sha: string(&report.data, "harness_sha256")?,
            }
            .build()
        })?;
        let mut builds = BTreeMap::new();
        for (side, built) in SIDES.into_iter().zip(results) {
            report.data["binary_sha256"][side] = json!(built.hash);
            report.data["build_receipts"][side] = built.receipt.clone();
            report.save()?;
            builds.insert(side.to_owned(), built);
        }
        Ok(builds)
    }

    fn verify_inputs(&self, report: &Report, builds: &BTreeMap<String, Built>) -> Result<()> {
        for head in HEADS {
            for (name, checksum) in object(&self.config.assets["models"][head])? {
                ensure!(
                    *checksum == digest(&self.models.join(head).join(name))?,
                    "model changed during measurement: {head}/{name}"
                );
            }
        }
        ensure!(
            assets::audio_hashes(&self.audio)? == report.data["audio_sha256"],
            "audio changed during measurement"
        );
        for side in SIDES {
            let receipt = &report.data["build_receipts"][side];
            let built = builds.get(side).context("missing role build")?;
            ensure!(
                digest(&built.original)? == string(receipt, "binary_sha256")?
                    && digest(&self.output.join(format!("{side}-build.jsonl")))?
                        == string(receipt, "build_jsonl_sha256")?,
                "ASR physical build evidence changed during measurement"
            );
        }
        Ok(())
    }

    fn measure(&self, report: &mut Report, trees: &mut Worktrees<'_>) -> Result<()> {
        let builds = self.build_pair(report, trees)?;
        // Build both first. Filesystem pages are warm, graph caches are cold.
        samples::run(self, report, &builds)?;
        self.verify_inputs(report, &builds)?;
        report.data["inputs_verified"] = json!(true);
        report.save()?;
        let result = quality::check_selected(self.config, &mut report.data, self.head);
        report.save()?;
        let ratios = result?;
        println!(
            "{}",
            crate::pretty_json(
                &json!({"ratios":ratios,"applied_text_reviews":report.data["applied_text_reviews"]})
            )?
        );
        Ok(())
    }
}

/// Retain a failing/incomplete report on any unsuccessful build, measurement or input check.
pub fn compare(config: &Config, args: &Args) -> Result<()> {
    ensure!(cfg!(target_os = "linux"), "RSS protocol requires Linux");
    let output = resolve_path(&args.output)?;
    fs::create_dir_all(&output)?;
    let head = args.head.as_deref();
    let mut report = Report::new(config, &output, head)?;
    let harness = fs::read(
        config
            .root
            .join("scripts/benchmarks/asr-tools/asr-revision-probe.rs"),
    )?;
    report.identify_revisions(config, args, &harness)?;
    let temporary = tempfile::Builder::new()
        .prefix("gigastt-asr-revisions-")
        .tempdir()?;
    let experiment = Experiment {
        config,
        head,
        output: &output,
        temporary: temporary.path(),
        models: temporary.path().join("models"),
        audio: temporary.path().join("audio"),
        target_dir: &args.target_dir,
        harness: &harness,
    };
    experiment.prepare(&mut report)?;
    with_worktrees(&config.root, |trees| experiment.measure(&mut report, trees))
}

#[cfg(test)]
mod tests;
