//! Independent lexical/casing comparison and immutable response metadata checks.
use crate::{
    alignment::{Op, align, edits},
    normalize,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub fn casing(reference: &str, hypothesis: &str) -> Result<Value> {
    let r = normalize::word_tokens(reference);
    let h = normalize::word_tokens(hypothesis);
    let a: Vec<_> = r
        .iter()
        .map(|word| word.to_lowercase().replace('ё', "е"))
        .collect();
    let b: Vec<_> = h
        .iter()
        .map(|word| word.to_lowercase().replace('ё', "е"))
        .collect();
    let mut matched = 0;
    let mut errors = 0;
    let mut counts = [0usize; 3];
    for step in align(&a, &b) {
        if step.op != Op::Eq {
            continue;
        }
        let i = step.reference.context("missing reference index")?;
        let j = step.hypothesis.context("missing hypothesis index")?;
        let ru = r[i].chars().next().is_some_and(char::is_uppercase);
        let hu = h[j].chars().next().is_some_and(char::is_uppercase);
        matched += 1;
        errors += usize::from(ru != hu);
        if ru && hu {
            counts[0] += 1;
        } else if !ru && hu {
            counts[1] += 1;
        } else if ru && !hu {
            counts[2] += 1;
        }
    }
    Ok(
        json!({"reference_words":r.len(),"case_sensitive_sdi":edits(&r,&h),
        "aligned_words":matched,"initial_case_errors":errors,"capitalization_tp_fp_fn":counts}),
    )
}

pub fn delta(base: &Value, candidate: &Value) -> Result<Vec<Value>> {
    let old = base["words"].as_array().context("missing baseline words")?;
    let new = candidate["words"]
        .as_array()
        .context("missing candidate words")?;
    ensure!(old.len() == new.len(), "word count changed");
    let mut differences = Vec::new();
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        ensure!(
            without(a, &["word"])? == without(b, &["word"])?,
            "word metadata changed"
        );
        let first = word(a)?;
        let second = word(b)?;
        ensure!(
            first.to_lowercase() == second.to_lowercase(),
            "lexical/punctuation change"
        );
        if first != second {
            let context = old[i.saturating_sub(5)..(i + 6).min(old.len())]
                .iter()
                .map(word)
                .collect::<Result<Vec<_>>>()?
                .join(" ");
            differences.push(json!({"index":i,"start":a["start"],"base":first,"candidate":second,"context":context}));
        }
    }
    let base_text = base["text"].as_str().context("baseline text")?;
    let candidate_text = candidate["text"].as_str().context("candidate text")?;
    ensure!(
        base_text.to_lowercase() == candidate_text.to_lowercase(),
        "rendered text changed beyond case"
    );
    ensure!(
        without(base, &["words", "text"])? == without(candidate, &["words", "text"])?,
        "response metadata changed"
    );
    Ok(differences)
}

fn word(value: &Value) -> Result<&str> {
    value["word"].as_str().context("word text")
}

fn without(value: &Value, fields: &[&str]) -> Result<serde_json::Map<String, Value>> {
    let mut object = value.as_object().context("response object")?.clone();
    for key in fields {
        object.remove(*key);
    }
    Ok(object)
}
