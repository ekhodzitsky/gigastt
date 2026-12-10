//! Validate exact reviewed punctuation pairs without normalizing measured transcripts.

use crate::{CASES, Config, HEADS, digest, field, hex_sha, read_json, string};
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeSet;

fn review_scope(review: &Value, asset_sha: &str) -> Result<()> {
    ensure!(
        HEADS.contains(&string(review, "head")?)
            && CASES.contains(&string(review, "case")?)
            && hex_sha(string(review, "base_revision")?, 40)
            && review["assets_sha256"] == asset_sha
            && !string(review, "rationale")?.trim().is_empty(),
        "invalid reviewed-text scope"
    );
    Ok(())
}

fn review_pair<'a>(review: &'a Value, lexical: &Regex) -> Result<(&'a str, &'a str)> {
    let before = string(review, "base_text")?;
    let after = string(review, "candidate_text")?;
    ensure!(
        !before.trim().is_empty() && !after.trim().is_empty() && before != after,
        "invalid reviewed-text pair"
    );
    let tokens = |text: &str| {
        lexical
            .find_iter(text)
            .map(|item| item.as_str().to_owned())
            .collect::<Vec<_>>()
    };
    ensure!(
        tokens(before) == tokens(after),
        "reviewed-text pair changes lexical content"
    );
    Ok((before, after))
}

pub(super) fn reviewed_texts(config: &Config, report: &Value, protocol: u64) -> Result<Vec<Value>> {
    if protocol == 1 {
        return Ok(Vec::new());
    }
    ensure!(
        report["reviewed_text_sha256"] == digest(&config.review_file)?,
        "missing or changed reviewed-text fingerprint"
    );
    let document = read_json(&config.review_file)?;
    ensure!(document["schema"] == 1, "invalid reviewed-text document");
    let reviews = field(&document, "reviews")?
        .as_array()
        .context("invalid reviewed-text document")?;
    let mut seen = BTreeSet::new();
    let asset_sha = digest(&config.assets_file)?;
    // Python [^\W_]+ accepts Unicode letters and numeric characters but not underscores.
    let lexical = Regex::new(r"[\p{L}\p{N}]+")?;
    for review in reviews {
        review_scope(review, &asset_sha)?;
        let (before, after) = review_pair(review, &lexical)?;
        let identity = (
            string(review, "base_revision")?,
            string(review, "head")?,
            string(review, "case")?,
            before,
            after,
        );
        ensure!(seen.insert(identity), "duplicate reviewed-text pair");
    }
    Ok(reviews.clone())
}
