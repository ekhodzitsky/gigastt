//! Inverse text normalization (ITN): Russian number-words → Arabic digits.
//!
//! The plain RNN-T recognition head ([`ModelVariant::Rnnt`](crate::model::ModelVariant::Rnnt))
//! spells numbers out as words (e.g. `"шестьдесят тысяч"`). This module turns
//! those number-word runs into digit tokens (`"60000"`) as an *optional*
//! post-processing pass. It runs **before** punctuation restoration so the
//! punctuator sees and cases the already-digitized text.
//!
//! [`apply_itn`] is the public entry point: whitespace-tokenize the input, run
//! the words→numbers state machine, merge adjacent short digit groups, then
//! rejoin with single spaces. Non-number tokens (and any punctuation attached
//! to them) pass through unchanged.
//!
//! Keep the grouping rules aligned with the WER scorer. This vocabulary
//! covers cardinal forms only, and the lookup also accepts capitalized words.

use std::{collections::HashMap, sync::LazyLock};

const UNIT: i64 = 1;
const TEN: i64 = 10;
const HUNDRED: i64 = 100;
const THOUSAND: i64 = 1000;
const MILLION: i64 = 1_000_000;

const NUMBER_FORMS: &[(i64, i64, &[&str])] = &[
    // Cardinals 0-9 with common case/gender forms.
    (0, UNIT, &["ноль", "ноля", "нолю", "нолем", "нолём", "ноле"]),
    (
        1,
        UNIT,
        &[
            "один",
            "одна",
            "одно",
            "одного",
            "одной",
            "одному",
            "одном",
            "одним",
        ],
    ),
    (2, UNIT, &["два", "две", "двух", "двум", "двумя"]),
    (3, UNIT, &["три", "трех", "трёх", "трем", "трём", "тремя"]),
    (
        4,
        UNIT,
        &[
            "четыре",
            "четырёх",
            "четырех",
            "четырём",
            "четырем",
            "четырьмя",
        ],
    ),
    (5, UNIT, &["пять", "пяти", "пятью"]),
    (6, UNIT, &["шесть", "шести", "шестью"]),
    (7, UNIT, &["семь", "семи", "семью"]),
    (8, UNIT, &["восемь", "восьми", "восьмью"]),
    (9, UNIT, &["девять", "девяти", "девятью"]),
    // Teens 10-19.
    (10, TEN, &["десять", "десяти", "десятью"]),
    (11, TEN, &["одиннадцать", "одиннадцати"]),
    (12, TEN, &["двенадцать", "двенадцати"]),
    (13, TEN, &["тринадцать", "тринадцати"]),
    (14, TEN, &["четырнадцать", "четырнадцати"]),
    (15, TEN, &["пятнадцать", "пятнадцати"]),
    (16, TEN, &["шестнадцать", "шестнадцати"]),
    (17, TEN, &["семнадцать", "семнадцати"]),
    (18, TEN, &["восемнадцать", "восемнадцати"]),
    (19, TEN, &["девятнадцать", "девятнадцати"]),
    // Tens 20-90.
    (20, TEN, &["двадцать", "двадцати"]),
    (30, TEN, &["тридцать", "тридцати"]),
    (40, TEN, &["сорок", "сорока"]),
    (50, TEN, &["пятьдесят", "пятидесяти"]),
    (60, TEN, &["шестьдесят", "шестидесяти"]),
    (70, TEN, &["семьдесят", "семидесяти"]),
    (80, TEN, &["восемьдесят", "восьмидесяти"]),
    (90, TEN, &["девяносто", "девяноста"]),
    // Hundreds 100-900.
    (100, HUNDRED, &["сто", "ста"]),
    (200, HUNDRED, &["двести", "двухсот"]),
    (300, HUNDRED, &["триста", "трехсот", "трёхсот"]),
    (400, HUNDRED, &["четыреста", "четырёхсот"]),
    (500, HUNDRED, &["пятьсот", "пятисот"]),
    (600, HUNDRED, &["шестьсот", "шестисот"]),
    (700, HUNDRED, &["семьсот", "семисот"]),
    (800, HUNDRED, &["восемьсот", "восьмисот"]),
    (900, HUNDRED, &["девятьсот", "девятисот"]),
    // Scale words (all common case forms).
    (
        1000,
        THOUSAND,
        &[
            "тысяча",
            "тысячи",
            "тысяч",
            "тысяче",
            "тысячу",
            "тысячей",
            "тысячам",
            "тысячами",
            "тысячах",
        ],
    ),
    (
        1_000_000,
        MILLION,
        &[
            "миллион",
            "миллиона",
            "миллионов",
            "миллиону",
            "миллионе",
            "миллионам",
            "миллионами",
            "миллионах",
        ],
    ),
];

static NUMBER_WORDS: LazyLock<HashMap<&str, (i64, i64)>> = LazyLock::new(|| {
    let mut words = HashMap::new();
    for &(value, scale, forms) in NUMBER_FORMS {
        for &form in forms {
            words.insert(form, (value, scale));
        }
    }
    words
});

#[derive(Default)]
struct Number {
    current: i64,
    total: i64,
    previous_scale: i64,
}

impl Number {
    fn flush(&mut self, tokens: &mut Vec<String>) {
        // Every scale is positive, even for the spoken digit zero.
        if self.previous_scale != 0 {
            tokens.push((self.total + self.current).to_string());
            *self = Self::default();
        }
    }

    fn push(&mut self, value: i64, scale: i64, tokens: &mut Vec<String>) {
        if matches!(scale, THOUSAND | MILLION) {
            // A bare scale word implies one, as in "тысяча рублей".
            self.total += self.current.max(1) * scale;
            self.current = 0;
        } else {
            // A repeated or increasing scale starts a new digit group.
            if self.current > 0 && scale >= self.previous_scale {
                self.flush(tokens);
            }
            self.current += value;
        }
        self.previous_scale = scale;
    }
}

fn words_to_numbers(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut number = Number::default();
    for token in text.split_whitespace() {
        if let Some(&(value, scale)) = NUMBER_WORDS.get(token.to_lowercase().as_str()) {
            number.push(value, scale, &mut tokens);
        } else {
            number.flush(&mut tokens);
            tokens.push(token.to_owned());
        }
    }
    number.flush(&mut tokens);
    tokens
}

fn is_digit_token(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit())
}

/// A single long digit token keeps the entire run space-separated.
fn merge_digit_groups(tokens: &[String]) -> String {
    let mut result = String::new();
    for group in tokens.chunk_by(|a, b| is_digit_token(a) && is_digit_token(b)) {
        let merge = group.iter().all(|token| token.len() <= 3);
        for (index, token) in group.iter().enumerate() {
            if !result.is_empty() && (index == 0 || !merge) {
                result.push(' ');
            }
            result.push_str(token);
        }
    }
    result
}

/// Apply inverse text normalization: convert Russian number-words to digits.
///
/// Whitespace-tokenizes the input, runs the words→numbers state machine, merges
/// adjacent short digit groups, and rejoins with single spaces. Non-number
/// tokens (and any punctuation attached to them) pass through unchanged.
///
/// Examples: `"двадцать один"` → `"21"`, `"две тысячи двадцать"` → `"2020"`,
/// `"шестьдесят тысяч"` → `"60000"`, `"позвони на шестьдесят"` →
/// `"позвони на 60"`.
pub fn apply_itn(text: &str) -> String {
    merge_digit_groups(&words_to_numbers(text))
}

#[cfg(test)]
mod tests;
