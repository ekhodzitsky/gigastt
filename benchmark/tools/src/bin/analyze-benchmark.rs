//! Print the original WER diagnostic and positional word-pair counts.
use anyhow::{Context, Result};
use gigastt_benchmark_tools::{display, read_json};
use indexmap::IndexMap;
use serde_json::Value;
use std::path::PathBuf;

fn required<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value
        .get(key)
        .with_context(|| format!("missing field {key}"))
}

fn number(value: &Value, key: &str) -> Result<f64> {
    required(value, key)?
        .as_f64()
        .with_context(|| format!("metric {key} is not numeric"))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    required(value, key)?
        .as_str()
        .with_context(|| format!("field {key} is not text"))
}

fn print_head(data: &Value) -> Result<()> {
    println!("Samples:   {}", display(required(data, "samples")?));
    println!("WER:       {}%", display(required(data, "wer")?));
    let fallback = Value::String("N/A".to_owned());
    println!(
        "95% CI:    [{}%, {}%]",
        display(data.get("ci_low").unwrap_or(&fallback)),
        display(data.get("ci_high").unwrap_or(&fallback))
    );
    println!(
        "Errors:    {} / {} words",
        display(required(data, "total_errors")?),
        display(required(data, "total_words")?)
    );
    println!("Score:     {}\n", display(required(data, "score")?));
    Ok(())
}

fn distribution(details: &[Value]) -> Result<()> {
    let mut wers: Vec<_> = details
        .iter()
        .map(|d| number(d, "wer"))
        .collect::<Result<_>>()?;
    let mean = wers.iter().sum::<f64>() / wers.len() as f64;
    wers.sort_by(f64::total_cmp);
    println!("WER distribution:");
    println!("  Min:    {:.1}%", wers[0]);
    println!("  Max:    {:.1}%", wers[wers.len() - 1]);
    println!("  Mean:   {mean:.1}%");
    println!("  Median: {:.1}%\n", wers[wers.len() / 2]);
    let mut high = Vec::new();
    for detail in details {
        let wer = number(detail, "wer")?;
        if wer >= 50.0 {
            high.push((detail, wer));
        }
    }
    println!("Samples with WER >= 50%: {}", high.len());
    for (detail, wer) in high.iter().take(20) {
        println!("  {wer:5.1}% | ref: {}", text(detail, "ref_norm")?);
        println!("            hyp: {}", text(detail, "hyp_norm")?);
    }
    println!();
    Ok(())
}

fn words(text: &str) -> Vec<&str> {
    text.split(|character: char| {
        character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
    })
    .filter(|word| !word.is_empty())
    .collect()
}

fn count_pairs(details: &[Value]) -> Result<IndexMap<(&str, &str), usize>> {
    let mut pairs = IndexMap::new();
    for detail in details {
        let reference: Vec<_> = words(text(detail, "ref_norm")?);
        let hypothesis: Vec<_> = words(text(detail, "hyp_norm")?);
        let common = reference.len().min(hypothesis.len());
        for (&a, &b) in reference.iter().zip(&hypothesis) {
            if a != b {
                *pairs.entry((a, b)).or_insert(0) += 1;
            }
        }
        for &word in &hypothesis[common..] {
            *pairs.entry(("(del)", word)).or_insert(0) += 1;
        }
        for &word in &reference[common..] {
            *pairs.entry((word, "(ins)")).or_insert(0) += 1;
        }
    }
    Ok(pairs)
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/benchmark_full.json"));
    let data = read_json(&path)?;
    print_head(&data)?;
    let details = match data.get("details") {
        None | Some(Value::Null) => &[][..],
        Some(value) => value
            .as_array()
            .context("details must be an array")?
            .as_slice(),
    };
    if details.is_empty() {
        println!("No per-sample details available.");
        return Ok(());
    }
    distribution(details)?;
    let mut pairs: Vec<_> = count_pairs(details)?.into_iter().collect();
    // Stable sort preserves Counter.most_common's first-occurrence ties.
    pairs.sort_by_key(|a| std::cmp::Reverse(a.1));
    println!("Top 20 error pairs (ref -> hyp):");
    for ((reference, hypothesis), count) in pairs.into_iter().take(20) {
        println!("  {count:3} | {reference:25} -> {hypothesis}");
    }
    Ok(())
}
