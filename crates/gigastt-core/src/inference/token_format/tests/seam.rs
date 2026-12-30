//! Assertions for case and metadata across window boundaries.
use super::{TokenInfo, WordInfo, stitch_chunk_words, stitch_chunk_words_retained};

pub(super) fn tokens(confidences: &[f32]) -> Vec<TokenInfo> {
    confidences
        .iter()
        .enumerate()
        .map(|(i, &confidence)| TokenInfo {
            token_id: i,
            frame_index: i,
            confidence,
        })
        .collect()
}

pub(super) fn texts(words: &[WordInfo]) -> Vec<&str> {
    words.iter().map(|w| w.word.as_str()).collect()
}

pub(super) fn word(text: &str, start: f64, end: f64) -> WordInfo {
    WordInfo::new(text, start, end, 1.0, None)
}

pub(super) fn assert_name(name: &str) {
    let old = vec![word("в", 22.5, 22.7), word(name, 23.1, 23.3)];
    let next = vec![word(name, 23.1, 23.3), word("сегодня", 23.5, 23.8)];
    let (out, retained) = stitch_chunk_words_retained(old, next, 22.0..=24.0);
    assert_eq!(retained, 1);
    assert_eq!(out[1].word, name);
}

pub(super) fn repeated_prefix() -> (Vec<WordInfo>, usize) {
    let old = vec![word("и", 22.7, 22.9), word("он", 23.1, 23.3)];
    let next = vec![word("и", 22.7, 22.9), word("Он", 23.1, 23.3)];
    stitch_chunk_words_retained(old, next, 22.0..=24.0)
}

pub(super) fn unmatched() -> Vec<WordInfo> {
    stitch_chunk_words(
        vec![word("сказал", 22.7, 22.9)],
        vec![word("Иван", 23.1, 23.3)],
        23.0,
    )
}

pub(super) fn assert_case_correction(lower: &str, capital: &str) {
    let prefix = word("короткие,", 22.5, 22.7);
    let old = vec![prefix.clone(), word(lower, 23.08, 23.3)];
    let mut first = WordInfo::new(capital, 23.12, 23.4, 0.75, Some(2));
    let tail = word("дальше", 23.6, 23.9);
    let next = vec![first.clone(), tail.clone()];
    let (out, retained) = stitch_chunk_words_retained(old, next, 22.0..=24.0);
    first.word = lower.into();
    assert_eq!(retained, 1);
    assert_eq!(
        serde_json::to_value(out).unwrap(),
        serde_json::to_value(vec![prefix, first, tail]).unwrap()
    );
}

pub(super) const SENTENCE_ENDS: [&str; 6] = [
    "конец.",
    "конец!",
    "конец?",
    "конец…",
    "конец.»",
    "конец!\")",
];

pub(super) const DISTINCT_FORMS: [(&str, &str); 6] = [
    ("по", "ПО"),
    ("gpu", "GPU"),
    ("kubernetes", "Kubernetes"),
    ("он,", "Он."),
    ("елки", "Ёлки"),
    ("яНдекс", "Яндекс"),
];

pub(super) fn assert_preserved(previous: &str, old: &str, new: &str) {
    let out = stitch_chunk_words(
        vec![word(previous, 22.5, 22.7), word(old, 23.1, 23.3)],
        vec![word(new, 23.1, 23.3)],
        23.0,
    );
    assert_eq!(out[1].word, new, "{previous}");
}

pub(super) fn ambiguous() -> Vec<WordInfo> {
    stitch_chunk_words(
        vec![
            word("и", 22.5, 22.7),
            word("да", 23.1, 23.2),
            word("да", 23.3, 23.4),
        ],
        vec![word("Да", 23.1, 23.2)],
        23.0,
    )
}

pub(super) fn unalignable() -> [Vec<WordInfo>; 2] {
    [
        vec![word("и", 22.4, 22.5), word("он", 22.6, 22.7)],
        (0..100).map(|_| word("он", 22.9, 23.0)).collect(),
    ]
}

pub(super) fn assert_edges() {
    let first = vec![word("Он", 23.1, 23.3)];
    let (out, retained) = stitch_chunk_words_retained(Vec::new(), first.clone(), 22.0..=24.0);
    assert_eq!(retained, 0);
    assert_eq!(out[0].word, "Он");
    let (out, retained) = stitch_chunk_words_retained(first, Vec::new(), 22.0..=24.0);
    assert_eq!(retained, 1);
    assert_eq!(out[0].word, "Он");
    let (out, retained) = stitch_chunk_words_retained(
        vec![word("он", 23.1, 23.3)],
        vec![word("Он", 23.1, 23.3)],
        22.0..=24.0,
    );
    assert_eq!(retained, 0);
    assert_eq!(out[0].word, "Он");
}

pub(super) fn older_winner() -> Vec<WordInfo> {
    stitch_chunk_words(
        vec![word("и", 22.5, 22.7), word("Он", 22.9, 23.0)],
        vec![word("он", 22.9, 23.0), word("ушёл", 23.5, 23.8)],
        23.0,
    )
}

pub(super) fn assert_repetitions(first: &str, second: &str) {
    let prefix = word("и", 22.5, 22.7);
    let next = vec![word(first, 23.1, 23.2), word(second, 23.3, 23.4)];
    let (out, retained) = stitch_chunk_words_retained(
        vec![prefix.clone(), word("да", 23.1, 23.2)],
        next.clone(),
        22.0..=24.0,
    );
    assert_preserved_tail(out, retained, prefix, next);
}

fn assert_preserved_tail(
    out: Vec<WordInfo>,
    retained: usize,
    prefix: WordInfo,
    next: Vec<WordInfo>,
) {
    assert_eq!(retained, 1);
    assert_eq!(
        serde_json::to_value(out).unwrap(),
        serde_json::to_value([vec![prefix], next].concat()).unwrap()
    );
}

pub(super) fn assert_distant_repeat(repeat_start: f64) {
    let out = stitch_chunk_words(
        vec![word("и", 22.5, 22.7), word("да", 23.08, 23.2)],
        vec![
            word("Да", 23.12, 23.3),
            word("да", repeat_start, repeat_start + 0.1),
        ],
        23.0,
    );
    assert_eq!(out[1].word, "да", "repeat at {repeat_start}");
    assert_eq!(out[2].start, repeat_start);
}

// Independent-window hypotheses from the pinned CPU/e2e_rnnt run.
pub(super) fn assert_reproduction(case: &serde_json::Value) {
    let words = |value: &serde_json::Value| -> Vec<WordInfo> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                WordInfo::new(
                    w["word"].as_str().unwrap(),
                    w["start"].as_f64().unwrap(),
                    w["end"].as_f64().unwrap(),
                    w["confidence"].as_f64().unwrap() as f32,
                    serde_json::from_value(w["speaker"].clone()).unwrap(),
                )
            })
            .collect()
    };

    let old = words(&case["old"]);
    let next = words(&case["new"]);
    let (out, retained) = stitch_chunk_words_retained(old, next, 22.0..=24.0);
    assert_eq!(
        serde_json::to_value(out).unwrap(),
        serde_json::to_value(words(&case["expected"])).unwrap(),
        "{}",
        case["id"]
    );
    assert_eq!(retained, case["retained"].as_u64().unwrap() as usize);
}

pub(super) fn trailing_overlap() -> (Vec<WordInfo>, usize) {
    // A 31.04 s file has windows [0, 24] and [7.08, 31.04].
    // The first new word is outside the old nominal midpoint +/-1 s band.
    let old = vec![
        word("Может,", 14.0, 14.4),
        word("оставить", 15.0, 15.5),
        word("один", 17.0, 17.3),
    ];
    let next = vec![word("Один", 17.0, 17.3), word("файл", 17.5, 17.9)];
    stitch_chunk_words_retained(old, next, 7.08..=24.0)
}

pub(super) fn assert_wide_name(name: &str) {
    let prefix = word("про", 15.0, 15.3);
    let next = vec![word(name, 17.0, 17.3), word("сегодня", 18.0, 18.4)];
    let (out, retained) = stitch_chunk_words_retained(
        vec![prefix.clone(), word(name, 17.0, 17.3)],
        next.clone(),
        7.08..=24.0,
    );
    assert_preserved_tail(out, retained, prefix, next);
}

pub(super) fn wide_ambiguous(duplicate_old: bool) -> Vec<WordInfo> {
    let mut old = vec![word("и", 15.0, 15.3), word("да", 17.0, 17.1)];
    let mut next = vec![word("Да", 17.0, 17.1)];
    if duplicate_old {
        old.push(word("да", 17.2, 17.3));
    } else {
        next.push(word("да", 17.2, 17.3));
    }
    let (out, _) = stitch_chunk_words_retained(old, next, 7.08..=24.0);
    out
}

pub(super) fn past_end() -> Vec<WordInfo> {
    let next = vec![word("Один", 24.96, 25.2)];
    let (out, _) = stitch_chunk_words_retained(
        vec![word("оставить", 15.0, 15.4), word("один", 24.96, 25.2)],
        next,
        7.08..=24.0,
    );
    out
}
