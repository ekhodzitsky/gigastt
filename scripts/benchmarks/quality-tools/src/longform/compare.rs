//! Compare complete geometry reports, retaining independent quality/resource results.
use crate::{alignment::edits, normalize, read_json, write_json};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Args)]
pub struct CompareOptions {
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub subset: bool,
}

struct Reports {
    baseline: Vec<Value>,
    candidate: Vec<Value>,
}

pub fn compare(options: &CompareOptions) -> Result<bool> {
    let reports = Reports::load(options)?;
    let summary = summarize(options, &reports)?;
    write_json(&options.candidate.join("comparison.json"), &summary)?;
    let (resources, disagreement) = resources(&reports)?;
    write_json(&options.candidate.join("resources.json"), &resources)?;
    write_json(
        &options.candidate.join("shift-disagreement.json"),
        &disagreement,
    )?;
    let mut failed = false;
    for (group, entry) in summary.as_object().context("summary")? {
        let b = sdi(entry, "baseline_sdi")?;
        let c = sdi(entry, "candidate_sdi")?;
        println!(
            "{group} {b:?} -> {c:?} {} changed",
            entry["changed"].as_array().context("changed")?.len()
        );
        if c.iter().sum::<u64>() > b.iter().sum::<u64>() {
            failed = true;
        }
    }
    if failed {
        eprintln!("WER regression; inspect comparison.json");
    }
    Ok(failed)
}

impl Reports {
    fn load(options: &CompareOptions) -> Result<Self> {
        let mut baseline: Vec<Value> = read_json(&options.baseline.join("results.json"))?;
        let candidate: Vec<Value> = read_json(&options.candidate.join("results.json"))?;
        let candidate_ids = ids(&candidate)?;
        if options.subset {
            baseline.retain(|r| {
                r["id"]
                    .as_str()
                    .is_some_and(|id| candidate_ids.contains(id))
            });
        }
        ensure!(
            ids(&baseline)? == candidate_ids,
            "baseline/candidate case sets differ"
        );
        let a: Value = read_json(&options.baseline.join("metadata.json"))?;
        let b: Value = read_json(&options.candidate.join("metadata.json"))?;
        ensure!(
            a["manifest_sha256"].is_string() && a["manifest_sha256"] == b["manifest_sha256"],
            "manifest mismatch"
        );
        Ok(Self {
            baseline,
            candidate,
        })
    }
}

fn ids(rows: &[Value]) -> Result<BTreeSet<&str>> {
    let mut ids = BTreeSet::new();
    for row in rows {
        let id = string(row, "id")?;
        ensure!(ids.insert(id), "duplicate case {id}");
    }
    Ok(ids)
}

fn index(rows: &[Value]) -> Result<BTreeMap<&str, &Value>> {
    rows.iter()
        .map(|row| Ok((string(row, "id")?, row)))
        .collect()
}

fn sdi(entry: &Value, key: &str) -> Result<[u64; 3]> {
    Ok(serde_json::from_value(entry[key].clone())?)
}

fn summarize(options: &CompareOptions, reports: &Reports) -> Result<Value> {
    let mut summary = serde_json::Map::new();
    let candidate = index(&reports.candidate)?;
    for baseline in &reports.baseline {
        let id = string(baseline, "id")?;
        let candidate = candidate.get(id).context("case missing")?;
        if baseline["mode"] == "short" {
            verify_short(options, id)?;
            continue;
        }
        let group = format!(
            "{}/{}",
            string(baseline, "head")?,
            string(baseline, "mode")?
        );
        let entry=summary.entry(group).or_insert_with(||json!({"reference_words":0,"baseline_sdi":[0,0,0],"candidate_sdi":[0,0,0],"changed":[]}));
        accumulate(entry, baseline, candidate, options)?;
    }
    for entry in summary.values_mut() {
        let words = integer(entry, "reference_words")?;
        ensure!(words > 0, "empty aggregate reference");
        for key in ["baseline", "candidate"] {
            let counts = sdi(entry, &format!("{key}_sdi"))?;
            entry[format!("{key}_wer")] =
                json!(100.0 * counts.iter().sum::<u64>() as f64 / words as f64);
        }
    }
    Ok(Value::Object(summary))
}

fn accumulate(entry: &mut Value, b: &Value, c: &Value, options: &CompareOptions) -> Result<()> {
    let words = integer(entry, "reference_words")?
        .checked_add(integer(b, "reference_words")?)
        .context("word total overflow")?;
    entry["reference_words"] = json!(words);
    for (variant, row) in [("baseline", b), ("candidate", c)] {
        let field = format!("{variant}_sdi");
        let previous = sdi(entry, &field)?;
        let other = sdi(row, "sdi")?;
        let combined = [
            previous[0] + other[0],
            previous[1] + other[1],
            previous[2] + other[2],
        ];
        entry[field] = json!(combined);
    }
    if b["text"] != c["text"] {
        let id = string(b, "id")?;
        let a: Value = read_json(&options.baseline.join(format!("{id}.json")))?;
        let z: Value = read_json(&options.candidate.join(format!("{id}.json")))?;
        let change = json!({"id":id,"before":b["text"],"after":c["text"],"before_sdi":b["sdi"],"after_sdi":c["sdi"],"before_words":a["words"],"after_words":z["words"]});
        entry["changed"]
            .as_array_mut()
            .context("changes")?
            .push(change);
    }
    Ok(())
}

fn verify_short(options: &CompareOptions, id: &str) -> Result<()> {
    let name = format!("{id}.json");
    let a: Value = read_json(&options.baseline.join(&name))?;
    let b: Value = read_json(&options.candidate.join(&name))?;
    ensure!(a == b, "short transcript changed: {id}");
    Ok(())
}

fn resources(reports: &Reports) -> Result<(Value, Vec<Value>)> {
    let mut resources = json!({});
    let mut disagreement = Vec::new();
    for (variant, rows) in [
        ("baseline", &reports.baseline),
        ("candidate", &reports.candidate),
    ] {
        resources[variant] = resource_summary(rows)?;
        let index = index(rows)?;
        for row in rows {
            if row["mode"] == "short" || integer(row, "shift")? == 0 {
                continue;
            }
            let key = format!(
                "{}-{}-0-{}",
                string(row, "sample")?,
                string(row, "head")?,
                string(row, "mode")?
            );
            let unshifted = index
                .get(key.as_str())
                .context("missing matching unshifted case")?;
            let before = normalize::longform(string(unshifted, "text")?);
            let after = normalize::longform(string(row, "text")?);
            disagreement.push(
                json!({"variant":variant,"id":row["id"],"sdi_vs_unshifted":edits(&before,&after)}),
            );
        }
    }
    Ok((resources, disagreement))
}

fn resource_summary(rows: &[Value]) -> Result<Value> {
    let peak = rows
        .iter()
        .map(|row| integer(row, "peak_rss_kib"))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .context("empty measurements")?;
    let mut rtfs = Vec::new();
    for row in rows.iter().filter(|row| row["mode"] == "serial") {
        let wall = row["wall_seconds"].as_f64().context("wall time")?;
        let audio = row["audio_seconds"].as_f64().context("audio duration")?;
        ensure!(
            wall.is_finite() && audio > 0.0 && audio.is_finite(),
            "invalid resource measurement"
        );
        rtfs.push(wall / audio);
    }
    ensure!(!rtfs.is_empty(), "no serial measurements");
    rtfs.sort_by(f64::total_cmp);
    let middle = rtfs.len() / 2;
    let median = if rtfs.len() % 2 == 0 {
        (rtfs[middle - 1] + rtfs[middle]) / 2.0
    } else {
        rtfs[middle]
    };
    Ok(json!({"peak_rss_kib":peak,"median_rtf":median}))
}

fn string<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key].as_str().with_context(|| format!("missing {key}"))
}
fn integer(row: &Value, key: &str) -> Result<u64> {
    row[key].as_u64().with_context(|| format!("invalid {key}"))
}
