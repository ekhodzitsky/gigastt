//! Frozen benchmark/harness/common.py normalization; not product ITN.
//! The tables preserve the measured number words, character classes, and
//! frozen brand/abbreviation mappings. Never extend them to lower WER.
mod numbers;
mod unicode;

use std::collections::HashMap;
use std::sync::LazyLock;

static ANGLICISMS: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    include_str!("anglicisms.tsv")
        .lines()
        .map(|line| line.split_once('\t').expect("static TSV"))
        .collect()
});
static EMPTY: &str = include_str!("empty_tokens.txt");
static ORDINALS: &str = include_str!("ordinal_suffixes.txt");
const STRIP: &str = "+№%-€₽.,!?;:\"'()[]{}«»—…";

pub fn longform(text: &str) -> Vec<String> {
    word_tokens(&text.to_lowercase().replace('ё', "е"))
}

pub fn word_tokens(text: &str) -> Vec<String> {
    text.split(|ch| !unicode::alnum(ch))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

pub fn raw(text: &str) -> Vec<String> {
    let content: String = text
        .to_lowercase()
        .replace('ё', "е")
        .chars()
        .filter(|ch| {
            ch.is_ascii_lowercase()
                || ('а'..='я').contains(ch)
                || ch.is_ascii_digit()
                || unicode::space(*ch)
        })
        .collect();
    content
        .split(unicode::space)
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

pub fn normalized(text: &str) -> anyhow::Result<Vec<String>> {
    let content = text
        .to_lowercase()
        .replace('ё', "е")
        .replace(['-', '‐', '‑', '‒', '–', '—', '―', '−'], " ");
    let tokens = tokenize(&content);
    let tokens = numbers::words_to_numbers(tokens)?;
    let tokens = merge_digits(&tokens);
    let tokens = drop_ordinals(&tokens);
    Ok(tokens.into_iter().filter_map(finish_token).collect())
}

fn token_kind(ch: char) -> u8 {
    if ch.is_ascii_lowercase() || ('а'..='я').contains(&ch) || ch == 'ё' {
        1
    } else if unicode::decimal(ch) {
        2
    } else if unicode::space(ch) {
        0
    } else {
        3
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut token = String::new();
    let mut kind = 0;
    for ch in text.chars() {
        let next = token_kind(ch);
        if next != kind || next == 3 {
            if !token.is_empty() {
                result.push(std::mem::take(&mut token));
            }
            kind = next;
        }
        if next != 0 {
            token.push(ch);
        }
    }
    if !token.is_empty() {
        result.push(token);
    }
    result
}

fn digits(token: &str) -> bool {
    !token.is_empty() && token.chars().all(unicode::digit)
}

fn merge_digits(tokens: &[String]) -> Vec<String> {
    let mut result = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if !digits(&tokens[i]) {
            result.push(tokens[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < tokens.len() && digits(&tokens[i]) {
            i += 1;
        }
        let group = &tokens[start..i];
        if group.iter().all(|token| token.chars().count() <= 3) {
            result.push(group.concat());
        } else {
            result.extend(group.iter().cloned());
        }
    }
    result
}

fn drop_ordinals(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .enumerate()
        .filter(|(i, token)| {
            *i == 0 || !digits(&tokens[i - 1]) || !ORDINALS.lines().any(|part| part == *token)
        })
        .map(|(_, token)| token.clone())
        .collect()
}

fn finish_token(token: String) -> Option<String> {
    let stripped = token.trim_matches(|ch| STRIP.contains(ch));
    if stripped.is_empty() || EMPTY.lines().any(|part| part == stripped) {
        return None;
    }
    Some(
        ANGLICISMS
            .get(stripped)
            .copied()
            .unwrap_or(stripped)
            .to_owned(),
    )
}

pub fn is_blank(text: &str) -> bool {
    text.chars().all(unicode::space)
}
