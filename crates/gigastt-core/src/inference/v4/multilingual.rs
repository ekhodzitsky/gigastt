//! Typed Multilingual-v2 language conditioning, not a language detector.

use std::{collections::BTreeSet, str::FromStr};

/// A batch-one Multilingual-v2 recognition hint. It conditions the encoder;
/// it does not report a detected language or constrain the transcript script.
///
/// The default is `auto`. Explicit strings are case-insensitive language tags
/// separated by hyphens. Identical tags are deduplicated before alias
/// expansion, so `kk-kz-en` has twice as much Kazakh weight as English.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanguageHint {
    counts: [u8; 32],
    total: u8,
}

impl LanguageHint {
    /// The 21 published language tags and `auto`, in model-vector order.
    pub const TAGS: [&'static str; 22] = [
        "auto", "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az",
        "tg", "de", "it", "nl", "pl", "pt", "tt",
    ];

    /// Exact float32 weights for the graph's 32 conditioning slots.
    /// Reserved slots are always zero.
    pub fn as_vector(self) -> [f32; 32] {
        self.counts
            .map(|count| f32::from(count) / f32::from(self.total))
    }
}

impl Default for LanguageHint {
    fn default() -> Self {
        let mut counts = [0; 32];
        counts[0] = 1;
        Self { counts, total: 1 }
    }
}

/// The supplied hint is not a supported Multilingual-v2 tag expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "invalid Multilingual-v2 language hint: use auto or hyphen-separated supported language tags"
)]
pub struct InvalidLanguageHint;

impl FromStr for LanguageHint {
    type Err = InvalidLanguageHint;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        // Bound parser work independently of the transport header/body limit.
        if value.is_empty() || value.len() > 128 || !value.is_ascii() {
            return Err(InvalidLanguageHint);
        }
        let normalized = value.to_ascii_lowercase();
        let mut counts = [0u8; 32];
        let mut total = 0u8;
        // Exact author ordering: duplicate spellings collapse first, while
        // distinct spellings (including kz vs kk) can add to one slot.
        for code in normalized.split('-').collect::<BTreeSet<_>>() {
            let code = match code.trim() {
                "kz" => "kk",
                code => code,
            };
            let slot = Self::TAGS
                .iter()
                .position(|&known| known == code)
                .ok_or(InvalidLanguageHint)?;
            counts[slot] += 1;
            total += 1;
        }
        Ok(Self { counts, total })
    }
}

#[cfg(test)]
mod tests;
