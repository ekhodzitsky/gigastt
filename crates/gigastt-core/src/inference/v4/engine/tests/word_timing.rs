use super::WordInfo;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::ops::Range;

pub(in super::super) fn word_report(words: &[WordInfo], spans: &[Range<usize>]) -> Vec<Value> {
    assert_eq!(words.len(), spans.len());
    words.iter().zip(spans).map(|(word, span)| json!({
        "text": word.word, "start": word.start, "end": word.end, "confidence": word.confidence,
        "speaker": word.speaker, "token_indices": span.clone().collect::<Vec<_>>(),
    })).collect()
}

pub(in super::super) fn reference_weighted_confidence(reference: &Value) -> Result<Option<f64>> {
    let refs = reference["author_word_confidence_groups"]
        .as_array()
        .context("missing confidence groups")?;
    if refs.is_empty() {
        Ok(None)
    } else {
        let mut weighted = 0.0;
        let mut weights = 0.0;
        for word in refs {
            let weight = word["end"].as_f64().context("word end")?
                - word["start"].as_f64().context("word start")?;
            weighted += weight * word["confidence"].as_f64().context("word confidence")?;
            weights += weight;
        }
        ensure!(weights > 0.0, "zero reference word durations");
        Ok(Some(weighted / weights))
    }
}
