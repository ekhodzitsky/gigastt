//! Per-request capability and duration checks.
use super::*;
use crate::error::GigasttError;
use crate::inference::{TranscribeRequest, TranscribeSource, TranscriptSnapshot};
pub(super) fn predecoded_source_budget_rejects_before_inference() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 101];
    let channels = vec![vec![0.0; 50], samples.clone()];
    for source in [
        TranscribeSource::Samples(&samples),
        TranscribeSource::Channels(&channels),
    ] {
        let req = TranscribeRequest::new(source).with_max_audio_secs(Some(100.0 / 16000.0));
        assert!(matches!(
            engine.transcribe_request(req, &mut guard),
            Err(GigasttError::AudioTooLong { .. })
        ));
    }
}

pub(super) fn predecoded_source_budget_accepts_exact_limit_and_default_conventions() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 100];
    let channels = vec![samples.clone(), samples.clone()];
    for limit in [
        None,
        Some(100.0 / 16000.0),
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        for source in [
            TranscribeSource::Samples(&samples),
            TranscribeSource::Channels(&channels),
        ] {
            engine
                .transcribe_request(
                    TranscribeRequest::new(source).with_max_audio_secs(limit),
                    &mut guard,
                )
                .unwrap();
        }
    }
}

pub(super) fn predecoded_source_budget_preserves_controls_on_rejection() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let samples = vec![0.0; 101];
    let progress = Arc::new(AtomicU64::new(77));
    let partial = Arc::new(TranscriptSnapshot::default());
    partial.store(crate::inference::TranscriptSegment::empty_final());
    let prior = serde_json::to_value(partial.get().unwrap()).unwrap();
    for cancelled in [false, true] {
        let req = TranscribeRequest::new(TranscribeSource::Samples(&samples))
            .with_max_audio_secs(Some(100.0 / 16000.0))
            .with_progress(Some(progress.clone()))
            .with_partial(Some(partial.clone()))
            .with_abort(Some(Arc::new(AtomicBool::new(cancelled))));
        let err = engine.transcribe_request(req, &mut guard).unwrap_err();
        if cancelled {
            assert!(matches!(err, GigasttError::Cancelled));
        } else {
            assert!(matches!(err, GigasttError::AudioTooLong { .. }));
        }
        assert_eq!(progress.load(Ordering::Relaxed), 77);
        assert_eq!(serde_json::to_value(partial.get().unwrap()).unwrap(), prior);
    }
}

#[cfg(feature = "file-decode")]
pub(super) fn source_budget_encoded_and_predecoded_boundaries_match() {
    let (engine, _tmp) = tiny_mock_engine();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    for count in [100, 101] {
        let pcm = vec![0.0; count];
        let channels = vec![pcm.clone()];
        let wav = bytes::Bytes::from(crate::test_support::pcm16_wav(&vec![0; count], 16000));
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), &wav).unwrap();
        let path = file.path().to_str().unwrap();
        for source in [
            TranscribeSource::Path(path),
            TranscribeSource::Bytes(wav.clone()),
            TranscribeSource::Samples(&pcm),
            TranscribeSource::Channels(&channels),
            TranscribeSource::ChannelStreams {
                data: wav.clone(),
                channels: 1,
            },
        ] {
            let result = engine.transcribe_request(
                TranscribeRequest::new(source).with_max_audio_secs(Some(100.0 / 16000.0)),
                &mut guard,
            );
            if count == 100 {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert!(
                    matches!(result, Err(GigasttError::AudioTooLong { .. })),
                    "{result:?}"
                );
            }
        }
    }
}

fn hotword_limits(engine: &Engine) {
    use crate::inference::{
        HotwordError, HotwordOverride, MAX_HOTWORD_PHRASE_CHARS, MAX_HOTWORDS_PER_REQUEST,
    };
    let check = |phrases, boost| engine.validate_hotwords(&HotwordOverride::new(phrases, boost));
    assert_eq!(check(vec![], None), Ok(()));
    assert_eq!(check(vec!["ok".into(), "fine".into()], Some(3.0)), Ok(()));
    let words = |n| (0..n).map(|i| format!("w{i}")).collect();
    assert_eq!(check(words(MAX_HOTWORDS_PER_REQUEST), None), Ok(()));
    assert_eq!(
        check(words(MAX_HOTWORDS_PER_REQUEST + 1), None),
        Err(HotwordError::TooManyHotwords)
    );
    let phrase = |n| vec!["а".repeat(n)];
    assert_eq!(check(phrase(MAX_HOTWORD_PHRASE_CHARS), None), Ok(()));
    assert_eq!(
        check(phrase(MAX_HOTWORD_PHRASE_CHARS + 1), None),
        Err(HotwordError::PhraseTooLong)
    );
}

pub(super) fn validate_flags_and_limits(engine: &Engine) {
    use crate::inference::OverrideError;

    assert!(!engine.has_vad(), "mock engine has no VAD");
    assert!(!engine.has_punctuator(), "mock engine has no punctuator");
    let check = |vad, punctuation, itn| {
        engine.validate_overrides(&TranscribeOverrides {
            vad,
            punctuation,
            itn,
        })
    };
    assert_eq!(
        engine.validate_overrides(&TranscribeOverrides::default()),
        Ok(())
    );
    assert_eq!(
        check(Some(true), None, None),
        Err(OverrideError::VadNotLoaded)
    );
    assert_eq!(check(Some(false), None, None), Ok(()));
    assert_eq!(
        check(None, Some(true), None),
        Err(OverrideError::PunctuationNotAvailable)
    );
    assert_eq!(check(None, Some(false), None), Ok(()));
    // ITN is model-free.
    assert_eq!(check(None, None, Some(true)), Ok(()));
    assert_eq!(check(None, None, Some(false)), Ok(()));
    hotword_limits(engine);
}
