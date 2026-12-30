use super::super::{ENCODER_SUBSAMPLING, HOP_LENGTH};
use super::*;

#[test]
#[allow(clippy::assertions_on_constants)] // intentional compile-time sanity check on the chunk constants
fn test_chunk_constants_sane() {
    // Window > overlap (positive stride) and threshold ≥ window so the
    // single-pass path covers everything up to one full window.
    assert!(CHUNK_WINDOW_SAMPLES_ORT > CHUNK_OVERLAP_SAMPLES);
    assert!(CHUNK_WINDOW_SAMPLES_ANE > CHUNK_OVERLAP_SAMPLES);
    assert!(CHUNK_THRESHOLD_SAMPLES >= CHUNK_WINDOW_SAMPLES_ORT);
    assert!(CHUNK_THRESHOLD_SAMPLES >= CHUNK_WINDOW_SAMPLES_ANE);
}

#[test]
fn test_window_spec_reproduces_legacy_chunk_geometry() {
    // The long-form loop used to derive its own window/stride and read the
    // overlap straight off `CHUNK_OVERLAP_SAMPLES`; it now takes all three
    // from the spec. Any divergence here moves every seam, so pin it.
    let frame_samples = HOP_LENGTH * ENCODER_SUBSAMPLING;
    for ane in [false, true] {
        let window = chunk_window_samples(ane);
        let legacy_stride = ((window - CHUNK_OVERLAP_SAMPLES) / frame_samples) * frame_samples;
        for ctc in [false, true] {
            let spec = window_spec(ane, ctc);
            assert_eq!(spec.window(), window, "window (ane={ane}, ctc={ctc})");
            assert_eq!(
                spec.stride(),
                legacy_stride,
                "stride (ane={ane}, ctc={ctc})"
            );
            assert_eq!(
                spec.overlap(),
                CHUNK_OVERLAP_SAMPLES,
                "overlap (ane={ane}, ctc={ctc})"
            );
            assert!(spec.is_single_pass(CHUNK_THRESHOLD_SAMPLES));
            assert!(!spec.is_single_pass(CHUNK_THRESHOLD_SAMPLES + 1));
        }
    }
}

#[test]
fn test_stream_max_window_samples_clamps() {
    // Default token resolves to the legacy 2.5 s constant.
    assert_eq!(stream_max_window_samples(2.5), STREAM_MAX_WINDOW_SAMPLES);
    // Floor: must exceed left context (1.5 s) + one stride (0.8 s).
    assert_eq!(
        stream_max_window_samples(0.5),
        (MIN_STREAM_WINDOW_SECS * 16000.0) as usize
    );
    // Ceiling: Conformer useful-context limit.
    assert_eq!(
        stream_max_window_samples(120.0),
        (MAX_STREAM_WINDOW_SECS * 16000.0) as usize
    );
    // In-range values pass through.
    assert_eq!(stream_max_window_samples(7.5), 16000 * 15 / 2);
}

#[test]
fn test_chunk_window_samples_backend_aware() {
    // ort / non-ANE: 24s keeps peak encoder activation bounded.
    assert_eq!(chunk_window_samples(false), 16000 * 24);
    // ANE: 30s fills bucket 3000 at ~99.97%.
    assert_eq!(chunk_window_samples(true), 16000 * 30);
    assert!(chunk_window_samples(true) > chunk_window_samples(false));
}
