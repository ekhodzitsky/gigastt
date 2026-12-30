use super::ExportParams;

#[test]
fn test_hotword_override_trims_phrases_and_skips_empty_fields() {
    let params = ExportParams {
        hotwords: Some(" сбер , , тинькофф ".into()),
        hotwords_boost: Some(3.5),
        ..Default::default()
    };
    let words = params.hotwords().unwrap();
    assert_eq!(words.phrases, ["сбер", "тинькофф"]);
    assert_eq!(words.boost, Some(3.5));
}

#[test]
fn test_hotword_override_distinguishes_omitted_and_empty_lists() {
    let mut params = ExportParams {
        hotwords_boost: Some(9.0),
        ..Default::default()
    };
    assert!(params.hotwords().is_none());
    for raw in ["", ",,,", " ,  , "] {
        params.hotwords = Some(raw.into());
        assert!(params.hotwords().unwrap().phrases.is_empty());
    }
}
