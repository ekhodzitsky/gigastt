//! Deterministic words-to-digits grouping from the frozen Python scorer.
use anyhow::{Context, Result};
use std::{collections::HashMap, sync::LazyLock};

static NUMBER_WORDS: LazyLock<HashMap<&str, (u64, u64)>> = LazyLock::new(|| {
    include_str!("number_words.tsv")
        .lines()
        .map(|line| {
            let mut fields = line.split('\t');
            let word = fields.next().expect("static word");
            let value = fields
                .next()
                .expect("static value")
                .parse()
                .expect("static integer");
            let scale = fields
                .next()
                .expect("static scale")
                .parse()
                .expect("static integer");
            (word, (value, scale))
        })
        .collect()
});

#[derive(Default)]
struct Number {
    current: u64,
    total: u64,
    previous_scale: u64,
    active: bool,
}

impl Number {
    fn flush(&mut self, result: &mut Vec<String>) -> Result<()> {
        if self.active {
            let value = self
                .total
                .checked_add(self.current)
                .context("number too large")?;
            result.push(value.to_string());
        }
        *self = Self::default();
        Ok(())
    }

    fn push(&mut self, value: u64, scale: u64, result: &mut Vec<String>) -> Result<()> {
        self.active = true;
        if matches!(scale, 1000 | 1_000_000) {
            let add = self
                .current
                .max(1)
                .checked_mul(scale)
                .context("number too large")?;
            self.total = self.total.checked_add(add).context("number too large")?;
            self.current = 0;
            self.previous_scale = scale;
            return Ok(());
        }
        if self.current > 0 && scale >= self.previous_scale {
            self.flush(result)?;
            self.current = value;
            self.active = true;
        } else {
            self.current = self
                .current
                .checked_add(value)
                .context("number too large")?;
        }
        self.previous_scale = scale;
        Ok(())
    }
}

pub(super) fn words_to_numbers(tokens: Vec<String>) -> Result<Vec<String>> {
    let mut result = Vec::new();
    let mut number = Number::default();
    for token in tokens {
        if let Some(&(value, scale)) = NUMBER_WORDS.get(token.as_str()) {
            number.push(value, scale, &mut result)?;
        } else {
            number.flush(&mut result)?;
            result.push(token);
        }
    }
    number.flush(&mut result)?;
    Ok(result)
}
