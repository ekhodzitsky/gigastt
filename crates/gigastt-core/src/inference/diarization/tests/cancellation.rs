use super::*;
use polyvoice::VoiceActivityDetector;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingEmbedder<'a> {
    calls: &'a AtomicUsize,
    cancelled: &'a AtomicBool,
}
impl Embedder for CountingEmbedder<'_> {
    fn dim(&self) -> usize {
        2
    }
    fn embed(&self, _: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.cancelled.store(true, Ordering::Relaxed);
        Ok(vec![1.0, 0.0])
    }
}
#[test]
fn test_diarization_embed_cancellation_stops_before_next_window() {
    let calls = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let inner = CountingEmbedder {
        calls: &calls,
        cancelled: &cancelled,
    };
    let abort = || cancelled.load(Ordering::Relaxed);
    let guarded = CancellableEmbedder {
        inner: &inner,
        abort: &abort,
    };
    let config = VadConfig::default();
    let pipeline = LegacyPipeline::new(DiaConfig::default(), config);
    let samples = vec![0.5; 16000 * 8];
    let mut vad = EnergyVad::new(-40.0, 16000, config.frame_size);
    assert!(pipeline.run(&samples, &guarded, &mut vad).is_err());
    assert!(guarded.embed(&samples).is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Without cancellation the unchanged pipeline reaches later windows.
    calls.store(0, Ordering::Relaxed);
    let expected = pipeline.run(&samples, &inner, &mut vad).unwrap();
    assert!(calls.load(Ordering::Relaxed) > 1);
    let guarded = CancellableEmbedder {
        inner: &inner,
        abort: &|| false,
    };
    let mut vad = CancellableVad {
        inner: EnergyVad::new(-40.0, 16000, config.frame_size),
        abort: &|| false,
    };
    let actual = pipeline.run(&samples, &guarded, &mut vad).unwrap();
    assert_eq!(actual.turns.len(), expected.turns.len());
    for (actual, expected) in actual.turns.iter().zip(&expected.turns) {
        assert_eq!(actual.time.start, expected.time.start);
        assert_eq!(actual.time.end, expected.time.end);
        assert_eq!(actual.speaker, expected.speaker);
    }
}

#[test]
fn test_diarization_vad_cancellation_prevents_processing() {
    let mut guarded = CancellableVad {
        inner: EnergyVad::new(-40.0, 16000, 512),
        abort: &|| true,
    };
    // Empty input normally succeeds, so the error proves the boundary check.
    assert!(guarded.process(&[]).is_err());
}
