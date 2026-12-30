use super::*;

#[test]
fn test_transcribe_request_builder_defaults() {
    let samples: &[f32] = &[];
    let req = TranscribeRequest::new(TranscribeSource::Samples(samples));
    assert!(matches!(req.source, TranscribeSource::Samples(_)));
    assert!(req.overrides.punctuation.is_none());
    assert!(req.hotwords.is_none());
    assert!(!req.diarization);
}

#[test]
fn test_transcribe_request_builder_chain() {
    let samples: &[f32] = &[];
    let hw = HotwordOverride::new(vec!["тест".into()], Some(3.0));
    let req = TranscribeRequest::new(TranscribeSource::Samples(samples))
        .with_overrides(TranscribeOverrides {
            punctuation: Some(false),
            itn: Some(true),
            vad: Some(false),
        })
        .with_hotwords(Some(&hw))
        .with_diarization(true);
    assert_eq!(req.overrides.punctuation, Some(false));
    assert_eq!(req.overrides.itn, Some(true));
    assert!(req.hotwords.is_some());
    assert!(req.diarization);
}
