use super::*;

// A duration-ceiling refusal must surface the *real* numbers polyvoice
// reported (not a re-derived guess) so the client sees both the input and
// the ceiling. This is the sole case that carries numbers.
#[test]
fn test_classify_offline_error_duration_ceiling_carries_numbers() {
    let outcome = classify_offline_error(LegacyPipelineError::AudioTooLong {
        actual_secs: 5400.0,
        max_secs: 3600.0,
    });
    assert_eq!(
        outcome,
        DiarizationOutcome::DurationCeiling {
            input_secs: 5400.0,
            ceiling_secs: 3600.0,
        }
    );
}

// Every other pipeline error collapses to `Failed` (logged, no numbers).
#[test]
fn test_classify_offline_error_other_is_failed() {
    assert_eq!(
        classify_offline_error(LegacyPipelineError::UnsupportedSampleRate {
            expected: 16_000,
            actual: 8_000,
        }),
        DiarizationOutcome::Failed
    );
}

// Missing models fail without panicking; the real-model oracle separately
// verifies rank-3 fbank input and CPU inference behavior.
#[test]
pub(in crate::inference) fn test_load_speaker_encoder_missing_model_errors() {
    let missing = Path::new("/nonexistent/gigastt-test/wespeaker_resnet34.onnx");
    let result = load_speaker_encoder(missing, 1);
    assert!(
        result.is_err(),
        "a missing WeSpeaker model must surface as Err, not panic or Ok"
    );
}

#[test]
fn test_probe_speaker_encoder_absent_returns_none() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(
        probe_speaker_encoder(dir.path()).is_none(),
        "missing wespeaker file must not advertise diarization"
    );
}

/// Presence of the speaker file only probes — no encoder session until
/// `get_or_load`. A zero-byte placeholder is enough to exercise the probe
/// without shipping the real WeSpeaker weights in unit tests.
#[test]
fn test_probe_speaker_encoder_defers_onnx_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("wespeaker_resnet34.onnx");
    std::fs::write(&path, b"").expect("write placeholder");

    let lazy = probe_speaker_encoder(dir.path()).expect("file present → probe succeeds");
    assert_eq!(lazy.path(), path.as_path());
    assert!(
        !lazy.is_loaded(),
        "probe must not open a speaker-encoder session at boot"
    );

    // Corrupt/empty speaker model fails once and stays failed (no retry storm).
    assert!(lazy.get_or_load().is_none());
    assert!(!lazy.is_loaded());
    assert!(
        lazy.get_or_load().is_none(),
        "failed load must be sticky until engine reload"
    );
}

#[test]
#[ignore = "requires the WeSpeaker diarization model"]
pub(in crate::inference) fn test_speaker_encoder_accepts_waveform_audio() {
    let model_path = Path::new(&crate::model::default_model_dir()).join("wespeaker_resnet34.onnx");
    let encoder = load_speaker_encoder(&model_path, 1).expect("speaker encoder should load");
    let samples: Vec<f32> = (0..24_000)
        .map(|i| {
            let phase = std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0;
            0.1 * phase.sin()
        })
        .collect();

    let embedding = encoder
        .embed(&samples)
        .expect("waveform must be converted to rank-3 fbank features");

    assert_eq!(embedding.len(), SPEAKER_EMBEDDING_DIM);
    assert!(embedding.iter().all(|value| value.is_finite()));
}

#[test]
#[ignore = "requires the WeSpeaker diarization model"]
fn test_lazy_speaker_encoder_loads_on_demand() {
    let model_dir = crate::model::default_model_dir();
    let lazy =
        probe_speaker_encoder(Path::new(&model_dir)).expect("WeSpeaker model should be present");
    assert!(!lazy.is_loaded());
    let enc = lazy.get_or_load().expect("first get_or_load should load");
    assert!(lazy.is_loaded());
    // Second call returns the same Arc (shared session pool).
    let enc2 = lazy.get_or_load().expect("second get_or_load");
    assert!(Arc::ptr_eq(&enc, &enc2));
}
