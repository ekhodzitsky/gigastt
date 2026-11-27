use super::*;
use crate::transcript::WordInfo;

#[test]
fn test_vad_file_preserves_source_offsets_gaps_and_eof() {
    let mut values = Vec::new();
    let output = assemble(
        &vec![0.0; 16_320],
        [320..640, 16_000..16_320],
        None,
        |part| {
            values.push(part.len());
            Ok(TranscribeResult {
                text: "нет".to_owned(),
                words: vec![WordInfo::new("нет", 0.0, 0.02, 0.75, None)],
                duration_s: 0.02,
                confidence: Some(0.75),
            })
        },
    )
    .unwrap();
    assert_eq!(values, [320, 320]);
    assert_eq!(output.text, "нет нет");
    assert_eq!(output.duration_s, 1.02);
    assert_eq!((output.words[0].start, output.words[0].end), (0.02, 0.04));
    assert_eq!((output.words[1].start, output.words[1].end), (1.0, 1.02));
}

#[test]
fn test_vad_file_rejects_invalid_plan_and_bad_word_timing() {
    let pcm = vec![0.0; 640];
    for wrong in [
        vec![320..640, 0..320],
        std::iter::once(0..319).collect(),
        std::iter::once(0..641).collect(),
    ] {
        assert!(assemble(&pcm, wrong, None, |_| panic!("validated before ASR")).is_err());
    }
    let bad = assemble(&pcm, std::iter::once(0..320), None, |_| {
        Ok(TranscribeResult {
            text: "bad".into(),
            words: vec![WordInfo::new("bad", 0.0, 0.020_000_1, 0.5, None)],
            duration_s: 0.02,
            confidence: Some(0.5),
        })
    });
    assert!(bad.is_err());
}

#[test]
fn test_vad_file_cancellation_never_returns_a_partial_transcript() {
    let pcm = vec![0.0; 640];
    let flag = AtomicBool::new(false);
    let mut calls = 0;
    let result = assemble(&pcm, [0..320, 320..640], Some(&flag), |_| {
        calls += 1;
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(TranscribeResult {
            text: "discarded".to_owned(),
            words: vec![],
            duration_s: 0.02,
            confidence: None,
        })
    });
    assert_eq!(calls, 1);
    assert!(matches!(result, Err(GigasttError::Cancelled)));
    let quiet = assemble(&pcm, [], None, |_| panic!("no segment, no ASR")).unwrap();
    assert_eq!(quiet.duration_s, 0.04);
    assert!(quiet.text.is_empty() && quiet.words.is_empty());
}
