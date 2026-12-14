//! Retain the exact raw measurement report, replacing stale passing evidence first.

use crate::{Config, commands, digest, hash_bytes, measured_heads};
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub struct Report {
    pub path: PathBuf,
    pub data: Value,
}

impl Report {
    pub fn new(config: &Config, output: &Path, head: Option<&str>) -> Result<Self> {
        let heads: Map<String, Value> = measured_heads(head)?
            .iter()
            .map(|head| ((*head).to_owned(), json!({"base":[],"candidate":[]})))
            .collect();
        let mut report = Self {
            path: output.join("report.json"),
            data: json!({"protocol":2,"applied_text_reviews":[],
            "assets":config.assets,"revisions":{},"binary_sha256":{},"build_receipts":{},"heads":heads}),
        };
        if let Some(selected) = head {
            report.data["selected_head"] = json!(selected);
        }
        // Invalidate stale evidence even if the review source can no longer be read.
        report.save()?;
        report.data["reviewed_text_sha256"] = json!(digest(&config.review_file)?);
        report.save()?;
        Ok(report)
    }

    pub fn save(&self) -> Result<()> {
        fs::write(&self.path, format!("{}\n", crate::pretty_json(&self.data)?))?;
        Ok(())
    }

    pub fn identify_revisions(
        &mut self,
        config: &Config,
        args: &super::Args,
        harness: &[u8],
    ) -> Result<String> {
        for (side, reference) in [
            ("base", args.base.as_str()),
            ("candidate", args.candidate.as_str()),
        ] {
            let argument = format!("{reference}^{{commit}}");
            let sha = commands::text(
                &config.root,
                &[
                    "git",
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    &argument,
                ],
            )?;
            ensure!(crate::hex_sha(&sha, 40), "missing immutable revision");
            self.data["revisions"][side] = json!(sha);
        }
        let base = crate::string(&self.data["revisions"], "base")?;
        let candidate = crate::string(&self.data["revisions"], "candidate")?;
        commands::run(
            &config.root,
            &["git", "merge-base", "--is-ancestor", base, candidate],
        )?;
        let harness_sha = hash_bytes(harness);
        self.data["harness_sha256"] = json!(harness_sha);
        self.data["rustc"] = json!(commands::text(&config.root, &["rustc", "--version"])?);
        self.data["platform"] = json!(platform(config)?);
        self.save()?;
        Ok(harness_sha)
    }
}

fn platform(config: &Config) -> Result<Vec<String>> {
    ["-s", "-n", "-r", "-v", "-m"]
        .iter()
        .map(|arg| commands::text(&config.root, &["uname", arg]))
        .collect()
}
