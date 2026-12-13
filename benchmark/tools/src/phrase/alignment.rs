//! Match local/full tokens without changing text normalization or coverage semantics.
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::{Value, json};
use std::{collections::BTreeSet, ops::Range};
use unicase::UniCase;

pub const RATE: u64 = 16000;

pub fn window_starts(positions: &[f64], frames: u64) -> Result<Vec<u64>> {
    ensure!(
        (1..=8).contains(&positions.len()) && positions.iter().all(|t| t.is_finite() && *t >= 0.0),
        "provide 1..8 finite nonnegative timestamps"
    );
    let mut starts = BTreeSet::new();
    for t in positions {
        let start = (*t / 22.0).floor() * 22.0;
        ensure!(start < u64::MAX as f64, "selected window outside source");
        let start = start as u64;
        let end = start
            .checked_add(52)
            .and_then(|s| s.checked_mul(RATE))
            .context("window offset overflow")?;
        ensure!(
            end < frames,
            "selected window is too close to the adjusted file tail; use an interior position"
        );
        starts.insert(start);
    }
    Ok(starts.into_iter().collect())
}

#[derive(Clone, Copy)]
pub struct Word<'a> {
    pub text: &'a str,
    pub start: f64,
}

/// Validate every word record and timestamp; never accept a missing words array.
pub fn validate_words(response: &Value) -> Result<Vec<Word<'_>>> {
    ensure!(response.is_object(), "response must be a JSON object");
    let array = response
        .get("words")
        .and_then(Value::as_array)
        .context("response must contain a words array")?;
    let mut words = Vec::new();
    let mut previous = -1.0;
    for item in array {
        let text = item
            .get("word")
            .and_then(Value::as_str)
            .context("invalid word record")?;
        let start = item
            .get("start")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .context("word timestamps must be finite numbers")?;
        let end = item
            .get("end")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .context("word timestamps must be finite numbers")?;
        ensure!(
            0.0 <= start && start <= end && start >= previous,
            "word timestamps must be ordered and nonnegative"
        );
        previous = start;
        words.push(Word { text, start });
    }
    Ok(words)
}

fn tokens(words: &[Word<'_>], pattern: &Regex) -> Vec<String> {
    let mut tokens = Vec::new();
    for word in words {
        let folded = UniCase::unicode(word.text).to_folded_case();
        tokens.extend(
            pattern
                .find_iter(&folded)
                .map(|token| token.as_str().to_owned()),
        );
    }
    tokens
}

#[derive(Clone, Copy, Default)]
struct Match {
    local: usize,
    full: usize,
    length: usize,
}

fn longest(local: &[String], full: &[String]) -> Match {
    let mut previous = vec![0; full.len() + 1];
    let mut best = Match::default();
    for (i, a) in local.iter().enumerate() {
        let mut lengths = vec![0; full.len() + 1];
        for (j, b) in full.iter().enumerate() {
            if a == b {
                let len = previous[j] + 1;
                lengths[j + 1] = len;
                // Iteration order and strict improvement match SequenceMatcher's
                // earliest local start, then earliest full start tie break.
                if len > best.length {
                    best = Match {
                        local: i + 1 - len,
                        full: j + 1 - len,
                        length: len,
                    };
                }
            }
        }
        previous = lengths;
    }
    best
}

struct Region {
    local: Range<usize>,
    full: Range<usize>,
}

fn matching_blocks(local: &[String], full: &[String]) -> Vec<Match> {
    let mut pending = vec![Region {
        local: 0..local.len(),
        full: 0..full.len(),
    }];
    let mut matches = Vec::new();
    while let Some(region) = pending.pop() {
        let found = longest(&local[region.local.clone()], &full[region.full.clone()]);
        if found.length == 0 {
            continue;
        }
        let block = Match {
            local: region.local.start + found.local,
            full: region.full.start + found.full,
            length: found.length,
        };
        if region.local.start < block.local && region.full.start < block.full {
            pending.push(Region {
                local: region.local.start..block.local,
                full: region.full.start..block.full,
            });
        }
        let a_end = block.local + block.length;
        let b_end = block.full + block.length;
        if a_end < region.local.end && b_end < region.full.end {
            pending.push(Region {
                local: a_end..region.local.end,
                full: b_end..region.full.end,
            });
        }
        matches.push(block);
    }
    matches.sort_by_key(|block| (block.local, block.full));
    coalesce(matches, local.len(), full.len())
}

fn coalesce(matches: Vec<Match>, local_len: usize, full_len: usize) -> Vec<Match> {
    let mut result: Vec<Match> = Vec::new();
    for block in matches {
        if let Some(previous) = result.last_mut()
            && previous.local + previous.length == block.local
            && previous.full + previous.length == block.full
        {
            previous.length += block.length;
        } else {
            result.push(block);
        }
    }
    result.push(Match {
        local: local_len,
        full: full_len,
        length: 0,
    });
    result
}

fn opcodes(local: &[String], full: &[String]) -> Vec<Value> {
    let mut result = Vec::new();
    let mut i = 0;
    let mut j = 0;
    for block in matching_blocks(local, full) {
        let operation = match (i < block.local, j < block.full) {
            (true, true) => Some("replace"),
            (true, false) => Some("delete"),
            (false, true) => Some("insert"),
            _ => None,
        };
        if let Some(operation) = operation {
            result.push(json!({"operation":operation,"local_tokens":local[i..block.local],"full_tokens":full[j..block.full]}));
        }
        i = block.local + block.length;
        j = block.full + block.length;
    }
    result
}

/// Compare text tokens and timestamp coverage separately within the interior.
pub fn compare(full: &[Word<'_>], local: &[Word<'_>], offset: u64) -> Result<Value> {
    let left = offset.checked_add(1).context("window overflow")?;
    let right = offset.checked_add(23).context("window overflow")?;
    let inside = |word: &Word<'_>| (left as f64..right as f64).contains(&word.start);
    let shifted: Vec<_> = local
        .iter()
        .map(|word| Word {
            text: word.text,
            start: word.start + offset as f64,
        })
        .filter(inside)
        .collect();
    let full_inside: Vec<_> = full.iter().copied().filter(inside).collect();
    // Python \w means Unicode letters/numbers and underscore (not combining marks).
    let pattern = Regex::new(r"[\p{L}\p{N}_]+")?;
    let local_tokens = tokens(&shifted, &pattern);
    let full_tokens = tokens(&full_inside, &pattern);
    let uncovered: Vec<_> = shifted
        .iter()
        .filter(|word| {
            !full
                .iter()
                .any(|other| (word.start - other.start).abs() <= 0.5)
        })
        .map(|word| word.start)
        .collect();
    let text_opcodes = opcodes(&local_tokens, &full_tokens);
    Ok(
        json!({"interval":[left,right],"local_tokens":local_tokens,"full_tokens":full_tokens,
        "text_opcodes":text_opcodes,"local_starts_without_full_start":uncovered}),
    )
}
