//! Backend parity tests. Keep exact test names stable for release checks.
#![cfg(any(
    all(feature = "candle", feature = "file-decode"),
    all(feature = "ane", target_os = "macos")
))]

use super::*;

#[cfg(all(feature = "ane", target_os = "macos", feature = "file-decode"))]
mod ane;
#[cfg(all(feature = "ane", target_os = "macos"))]
mod concurrent;

#[cfg(feature = "file-decode")]
fn load(
    path: &Path,
    factory: Box<dyn RuntimeFactory>,
    execution_provider: &'static str,
) -> Result<Engine, GigasttError> {
    let options = LoadOptions {
        execution_provider,
        ..LoadOptions::cpu(1, 1)
    };
    Engine::load_with_factory(path, None, factory, options)
}

#[cfg(all(feature = "candle", feature = "file-decode"))]
fn candle_engines() -> (Engine, Engine) {
    let model_dir = crate::model::default_model_dir();
    let path = Path::new(&model_dir);
    let ort = load(path, crate::runtime::cpu_factory(), "cpu").expect("ort engine should load");
    let candle =
        load(path, crate::runtime::candle_factory(), "candle").expect("candle engine should load");
    (ort, candle)
}

#[cfg(all(feature = "candle", feature = "file-decode"))]
const FIXTURES: [&str; 2] = [
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../gigastt/tests/fixtures/golos_00.wav"
    ),
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../gigastt/tests/fixtures/golos_01.wav"
    ),
];

/// Both engines load the same model directory. Candle reads the sibling
/// safetensors. Exact per-stage parity requires identical file transcripts.
#[cfg(all(feature = "candle", feature = "file-decode"))]
#[test]
#[ignore = "requires v3_rnnt model + candle/*.safetensors"]
fn candle_ort_transcription_parity() {
    let (ort_engine, candle_engine) = candle_engines();
    for fixture in FIXTURES {
        let mut ort_guard = ort_engine.pool.checkout_blocking().expect("ort checkout");
        let ort_text = ort_engine
            .transcribe_file(fixture, &mut ort_guard)
            .expect("ort transcription")
            .text;

        let mut candle_guard = candle_engine
            .pool
            .checkout_blocking()
            .expect("candle checkout");
        let candle_text = candle_engine
            .transcribe_file(fixture, &mut candle_guard)
            .expect("candle transcription")
            .text;

        eprintln!("fixture = {fixture}");
        eprintln!("ort    = {ort_text:?}");
        eprintln!("candle = {candle_text:?}");

        assert_eq!(
            ort_text, candle_text,
            "candle transcript diverges from ort for {fixture}:\n  ort    = {ort_text:?}\n  candle = {candle_text:?}"
        );
    }
}

#[cfg(all(feature = "candle", feature = "file-decode"))]
fn streamed(
    engine: &Engine,
    triplet: &mut SessionTriplet,
    samples: &[f32],
    backend: &str,
) -> String {
    let mut state = engine.create_state(false);
    let mut text = String::new();
    let mut append = |segment: TranscriptSegment| {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(segment.text.trim());
    };
    for chunk in samples.chunks(8_000) {
        let segments = engine
            .process_chunk(chunk, &mut state, triplet)
            .unwrap_or_else(|e| panic!("{backend} process_chunk must not error: {e:?}"));
        for segment in segments {
            append(segment);
        }
    }
    if let Some(segment) = engine.finish_stream(&mut state, triplet) {
        append(segment);
    }
    text
}

/// Require exact transcript parity for ordered half-second PCM packets,
/// including the last segment returned when the stream finishes.
#[cfg(all(feature = "candle", feature = "file-decode"))]
#[test]
#[ignore = "requires v3_rnnt model + candle/*.safetensors"]
fn candle_ort_streaming_parity() {
    let (ort_engine, candle_engine) = candle_engines();
    for fixture in FIXTURES {
        let samples = audio::decode_audio_file(fixture)
            .unwrap_or_else(|e| panic!("failed to decode {fixture}: {e:#}"));
        let mut ort_guard = ort_engine.pool.checkout_blocking().expect("ort checkout");
        let ort_text = streamed(&ort_engine, &mut ort_guard, &samples, "ort");
        let mut candle_guard = candle_engine
            .pool
            .checkout_blocking()
            .expect("candle checkout");
        let candle_text = streamed(&candle_engine, &mut candle_guard, &samples, "candle");
        eprintln!("fixture = {fixture}");
        eprintln!("ort    (streamed) = {ort_text:?}");
        eprintln!("candle (streamed) = {candle_text:?}");

        assert_eq!(
            ort_text, candle_text,
            "candle streamed transcript diverges from ort for {fixture}:\n  ort    = {ort_text:?}\n  candle = {candle_text:?}"
        );
    }
}

/// Check encoder length equality and compare all 15 transcripts against
/// ORT and the references. FP16 pad-up can flip a borderline token, so
/// apply both per-clip and mean WER limits after printing the table.
#[cfg(all(feature = "ane", target_os = "macos", feature = "file-decode"))]
#[test]
#[ignore = "requires v3_rnnt model + ~/.gigastt/models/ane/*.mlpackage + ANE hardware"]
fn ane_ort_transcription_parity() {
    ane::transcription_parity();
}

/// END-TO-END RTFx measurement.
///
/// For the fixtures that take the ANE path (>= 384 mel frames, >= 50% fill),
/// measures FULL-PIPELINE wall time (audio decode -> mel -> encoder -> RNN-T
/// greedy decode -> text) through the ANE engine and the ort baseline, warm
/// (first run discarded), median of >= 5. Reports RTFx (audio_secs / median_s)
/// for each engine and the speedup ratio ANE/ort. This quantifies how little
/// of the encoder-only ~230x ANE speedup survives the CPU-bound RNN-T decode
/// loop: the encoder is nearly free on the ANE, but end-to-end the pipeline is
/// decode-bound, so the realized full-pipeline speedup is only ~3.7x.
///
/// Run with:
/// `cargo test -p gigastt-core --features ane --lib -- --ignored --nocapture ane_e2e_rtfx`
#[cfg(all(feature = "ane", target_os = "macos", feature = "file-decode"))]
#[test]
#[ignore = "requires v3_rnnt model + ~/.gigastt/models/ane/*.mlpackage + ANE hardware"]
fn ane_e2e_rtfx() {
    ane::e2e_rtfx();
}

/// All four prediction threads share one loaded model. Compare all 20
/// outputs with the single-threaded reference, including shape and finiteness.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[test]
#[ignore = "requires ~/.gigastt/models/ane/gigaam_v3_encoder_768.mlpackage + ANE hardware"]
fn ane_concurrent_prediction_deterministic() -> anyhow::Result<()> {
    concurrent::deterministic()
}
