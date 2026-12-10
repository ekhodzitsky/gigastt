//! Adjudicate shifted hypothesis differences independently against reference tokens.
use super::{HEADS, SHIFTS};
use crate::{
    alignment::{Op, align},
    normalize,
    prepare::Manifest,
    read_json, write_json,
};
use anyhow::{Context, Result};
use clap::Args;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Args)]
pub struct ResidualOptions {
    #[arg(long)]
    pub run: PathBuf,
    #[arg(long)]
    pub windows: Option<PathBuf>,
    #[arg(long, default_value = "long_example")]
    pub sample: String,
    #[arg(long)]
    pub output: PathBuf,
}

struct Hypothesis {
    tokens: Vec<Value>,
    verdict: BTreeMap<usize, Value>,
    sdi: [usize; 3],
}

pub fn residuals(options: &ResidualOptions, manifest: &Manifest) -> Result<()> {
    let sample = manifest
        .samples
        .iter()
        .find(|s| s.id == options.sample)
        .context("unknown sample")?;
    let reference = normalize::longform(&sample.reference);
    let mut report = json!({"sample":options.sample,"reference_words":reference.len(),"heads":{}});
    for head in HEADS {
        let hyps = hypotheses(options, head, &reference)?;
        let entry = report_head(options, head, &hyps)?;
        println!("{head} S/D/I by shift {}", entry["sdi_vs_reference"]);
        print_disagreements(&entry)?;
        report["heads"][head] = entry;
    }
    write_json(&options.output, &report)
}

fn hypotheses(
    options: &ResidualOptions,
    head: &str,
    reference: &[String],
) -> Result<BTreeMap<usize, Hypothesis>> {
    let mut result = BTreeMap::new();
    for shift in SHIFTS {
        let path = options
            .run
            .join(format!("{}-{head}-{shift}-serial.json", options.sample));
        let transcript: Value = read_json(&path)?;
        let tokens = timed_tokens(transcript["words"].as_array().context("words")?, shift)?;
        let ops = align(reference, &token_words(&tokens)?);
        let mut sdi = [0; 3];
        let mut verdict = BTreeMap::new();
        for op in ops {
            if let Some(j) = op.hypothesis {
                verdict.insert(
                    j,
                    json!([op_text(op.op), op.reference.map(|i| reference[i].as_str())]),
                );
            }
            match op.op {
                Op::Sub => sdi[0] += 1,
                Op::Del => sdi[1] += 1,
                Op::Ins => sdi[2] += 1,
                Op::Eq => {}
            }
        }
        result.insert(
            shift,
            Hypothesis {
                tokens,
                verdict,
                sdi,
            },
        );
    }
    Ok(result)
}

fn op_text(op: Op) -> &'static str {
    match op {
        Op::Eq => "eq",
        Op::Sub => "sub",
        Op::Del => "del",
        Op::Ins => "ins",
    }
}
fn rounded(value: f64, digits: usize) -> Result<f64> {
    Ok(format!("{value:.digits$}").parse()?)
}

fn timed_tokens(words: &[Value], shift: usize) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    for word in words {
        let text = word["word"].as_str().context("word text")?;
        let start = number(word, "start")? - shift as f64;
        let end = number(word, "end")? - shift as f64;
        for token in normalize::longform(text) {
            result.push(json!({"tok":token,"word":text,"start":rounded(start,2)?,
                "end":rounded(end,2)?,"confidence":rounded(number(word,"confidence")?,3)?}));
        }
    }
    Ok(result)
}

fn number(value: &Value, key: &str) -> Result<f64> {
    value[key]
        .as_f64()
        .with_context(|| format!("invalid {key}"))
}
fn token_words(tokens: &[Value]) -> Result<Vec<String>> {
    tokens
        .iter()
        .map(|token| Ok(token["tok"].as_str().context("token")?.to_owned()))
        .collect()
}

fn report_head(
    options: &ResidualOptions,
    head: &str,
    hyps: &BTreeMap<usize, Hypothesis>,
) -> Result<Value> {
    let mut sdi = serde_json::Map::new();
    for (shift, hyp) in hyps {
        sdi.insert(shift.to_string(), json!(hyp.sdi));
    }
    let mut disagreements = serde_json::Map::new();
    for shift in [3, 22] {
        let items = disagreement_items(options, head, shift, hyps)?;
        disagreements.insert(
            shift.to_string(),
            json!({"count":items.len(),"items":items}),
        );
    }
    Ok(json!({"sdi_vs_reference":sdi,"disagreements":disagreements}))
}

fn disagreement_items(
    options: &ResidualOptions,
    head: &str,
    shift: usize,
    hyps: &BTreeMap<usize, Hypothesis>,
) -> Result<Vec<Value>> {
    let a = hyps.get(&0).context("unshifted hypothesis")?;
    let b = hyps.get(&shift).context("shifted hypothesis")?;
    let mut items = Vec::new();
    for op in align(&token_words(&a.tokens)?, &token_words(&b.tokens)?) {
        if op.op == Op::Eq {
            continue;
        }
        let mut item = json!({"op":op_text(op.op)});
        if let Some(i) = op.reference {
            item["shift0"] = with_verdict(a, i)?;
        }
        if let Some(j) = op.hypothesis {
            item["shifted"] = with_verdict(b, j)?;
        }
        if options.windows.is_some() {
            let span = if item["shift0"].is_null() {
                &item["shifted"]
            } else {
                &item["shift0"]
            };
            item["window_copies"] = window_copies(options, head, shift, span)?;
        }
        items.push(item);
    }
    Ok(items)
}

fn with_verdict(hyp: &Hypothesis, index: usize) -> Result<Value> {
    let mut value = hyp.tokens.get(index).context("token index")?.clone();
    value["vs_reference"] = hyp.verdict.get(&index).cloned().unwrap_or_default();
    Ok(value)
}

fn window_copies(
    options: &ResidualOptions,
    head: &str,
    shift: usize,
    span: &Value,
) -> Result<Value> {
    let directory = options.windows.as_ref().context("windows directory")?;
    let mut copies = serde_json::Map::new();
    for s in [0, shift] {
        let windows: Vec<Value> =
            read_json(&directory.join(format!("{}-{head}-{s}-windows.json", options.sample)))?;
        let mut matching = Vec::new();
        for window in windows {
            let start = number(&window, "start")? - s as f64;
            let span_start = number(span, "start")?;
            if !(start <= span_start && span_start <= start + 24.0) {
                continue;
            }
            let hits = window_hits(&window, span, s)?;
            matching.push(json!({"window":[rounded(start,2)?,rounded(start+24.0,2)?],
                "seam":rounded(number(&window,"midpoint")?-s as f64,2)?,"copy":hits}));
        }
        if !matching.is_empty() {
            copies.insert(s.to_string(), json!(matching));
        }
    }
    Ok(Value::Object(copies))
}

fn window_hits(window: &Value, span: &Value, shift: usize) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    for word in window["words"].as_array().context("window words")? {
        let start = number(word, "start")? - shift as f64;
        let end = number(word, "end")? - shift as f64;
        if start < number(span, "end")? + 0.05 && end > number(span, "start")? - 0.05 {
            result.push(json!([
                word["word"],
                rounded(start, 2)?,
                rounded(end, 2)?,
                rounded(number(word, "confidence")?, 3)?
            ]));
        }
    }
    Ok(result)
}

fn print_disagreements(entry: &Value) -> Result<()> {
    for shift in [3, 22] {
        let block = &entry["disagreements"][shift.to_string()];
        for item in block["items"].as_array().context("items")? {
            let a = &item["shift0"];
            let b = &item["shifted"];
            println!(
                "  shift {shift}: {} {} | {} {} @ {}s",
                a["word"].as_str().unwrap_or("-"),
                a["vs_reference"],
                b["word"].as_str().unwrap_or("-"),
                b["vs_reference"],
                if a.is_null() {
                    &b["start"]
                } else {
                    &a["start"]
                }
            );
        }
    }
    Ok(())
}
