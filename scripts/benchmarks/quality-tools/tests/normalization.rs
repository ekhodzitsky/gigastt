use gigastt_quality_tools::{alignment, normalize};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    text: String,
    normalized: Vec<String>,
    raw: Vec<String>,
}

#[test]
fn test_frozen_python_scorer_vectors() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("normalization.json")).unwrap();
    for case in cases {
        assert_eq!(
            normalize::normalized(&case.text).unwrap(),
            case.normalized,
            "{:?}",
            case.text
        );
        assert_eq!(normalize::raw(&case.text), case.raw, "{:?}", case.text);
    }
}

#[test]
fn test_phrase_loss_is_not_hidden_by_aggregate_wer() {
    let result = alignment::score("one two three four five six seven", "one six seven").unwrap();
    assert_eq!(result.reference_words, 7);
    assert_eq!(result.edits, 4);
    assert_eq!(result.deletion_runs, 1);
    assert_eq!(result.words_in_deletion_runs, 4);
    assert_eq!(
        alignment::score("one two three four", "")
            .unwrap()
            .words_in_deletion_runs,
        4
    );
    assert_eq!(
        alignment::score("one two three four", "one other three four")
            .unwrap()
            .deletion_runs,
        0
    );
    assert!(alignment::score("", "some text").is_err());
}
