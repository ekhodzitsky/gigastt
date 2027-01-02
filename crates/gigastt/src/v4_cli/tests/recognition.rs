//! Public Full Dual contract from the verified v4 FP32 CPU pack on Golos 06.
use gigastt_core::inference::{
    audio::decode_audio_file,
    v4::{V4Engine, V4Pcm},
};
use std::path::Path;

#[test]
#[ignore = "requires GIGASTT_QUALIFIED_V4_PACK_DIR pointing to the local v4 RNNT file pack"]
fn test_v4_full_dual_keeps_spoken_end_before_punctuation() -> anyhow::Result<()> {
    let dir = std::env::var_os("GIGASTT_QUALIFIED_V4_PACK_DIR").expect("verified file pack");
    let engine = V4Engine::load_with_runtime(Path::new(&dir), None)?;
    let pcm = decode_audio_file("tests/fixtures/golos_06.wav")?;
    let both = engine.transcribe_both(V4Pcm::full(&pcm), None)?;
    let raw = both.raw;
    let e2e = both.e2e;
    assert_eq!(
        raw.text,
        "любовницы две тысячи тринадцать пятнадцатый сезон"
    );
    assert_eq!(e2e.text, "Любовницы, 2013, пятнадцатый сезон.");
    for (result, count, score) in [(&raw, 6, 0.9369506), (&e2e, 4, 0.78354084)] {
        assert_eq!(result.duration_s, 5.0);
        assert_eq!(result.grid.valid_samples(), 80000);
        assert_eq!(result.words.len(), count);
        assert_eq!(result.tokens.len(), 24);
        assert!((result.confidence.unwrap() - score).abs() <= 0.001);
    }
    let period = &e2e.tokens[23];
    assert_eq!((period.id, period.frame), (898, 123));
    assert!((period.confidence - 0.758852).abs() <= 0.001);
    let last = &e2e.words[3];
    assert_eq!(last.word, "сезон.");
    assert!((last.start - 3.80).abs() <= 1e-9);
    assert!((last.end - 4.08).abs() <= 1e-9);
    assert!((last.confidence - 0.825329).abs() <= 0.001);
    Ok(())
}
