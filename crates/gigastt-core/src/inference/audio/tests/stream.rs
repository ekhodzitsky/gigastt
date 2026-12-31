//! Streaming decode equivalence, channel selection and preparation.
use super::*;
#[cfg(feature = "file-decode")]
use bytes::Bytes;

mod channels;
#[cfg(feature = "file-decode")]
mod resampling;
#[cfg(feature = "file-decode")]
use resampling::*;

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_matches_whole_buffer_resample_48k() {
    let pcm = sweep_pcm(48_000, 2.5);
    check_mono_equivalence(&pcm, 48_000, "48k sweep mono");
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_matches_whole_buffer_resample_44k1() {
    let pcm = sweep_pcm(44_100, 2.5);
    check_mono_equivalence(&pcm, 44_100, "44.1k sweep mono");
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_matches_whole_buffer_resample_stereo_48k() {
    let left = sweep_pcm(48_000, 2.5);
    let right: Vec<i16> = left.iter().rev().copied().collect();
    check_stereo_equivalence(&left, &right, 48_000, "48k sweep stereo");
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_matches_whole_buffer_resample_stereo_44k1() {
    let left = sweep_pcm(44_100, 2.5);
    let right: Vec<i16> = left.iter().rev().copied().collect();
    check_stereo_equivalence(&left, &right, 44_100, "44.1k sweep stereo");
}

#[cfg(feature = "file-decode")]
#[test]
#[ignore = "~50 s in debug; long-duration numeric gate, run on main push"]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_long_44k1_input_holds_phase_better_than_whole_buffer() {
    check_long_tone();
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_streaming_decode_matches_whole_buffer_resample_fixture() {
    // The fixture is exactly one staging chunk long, so on its own it drains
    // once and never crosses a chunk boundary — the seam this test exists to
    // guard would go unobserved. Doubling it puts a full flush on each side of
    // a boundary plus a short tail, so a resampler that dropped its FIR history
    // between flushes shows up here.
    let pcm = [fixture_tone_pcm(), fixture_tone_pcm()].concat();
    assert!(
        pcm.len() > crate::inference::audio::resample::RESAMPLE_STAGING_FRAMES,
        "fixture must span more than one staging flush, got {} samples",
        pcm.len()
    );
    check_mono_equivalence(&pcm, 48_000, "fixture 48k");
    check_mono_equivalence(&pcm, 44_100, "fixture 44.1k");
}

#[cfg(feature = "file-decode")]
#[test]
fn test_streaming_decode_16k_input_is_bit_identical() {
    check_pcm16_passthrough();
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_telephony_raw_streaming_matches_whole_buffer_resample() {
    // 8 kHz G.711 upsamples to 16 kHz through the same staged path. Long
    // enough to fill the staging buffer more than once — at 2.5 s the whole
    // clip fits in a single flush and no chunk boundary is ever crossed.
    let pcm = sweep_pcm(8_000, 12.5);
    assert!(
        pcm.len() > crate::inference::audio::resample::RESAMPLE_STAGING_FRAMES,
        "clip must span more than one staging flush, got {} samples",
        pcm.len()
    );
    let mut encoder = audio_codec::pcmu::PcmuEncoder::new();
    let encoded = encode_telephony(&mut encoder, &pcm);
    let mut decoder = audio_codec::pcmu::PcmuDecoder::new();
    let round_tripped = decode_telephony_pcm(&mut decoder, &encoded);
    let at_source: Vec<f32> = round_tripped
        .iter()
        .map(|&s| f32::from(s) / 32768.0)
        .collect();
    let reference = resample(&at_source, SampleRate(8_000), SampleRate(16_000)).unwrap();
    let streamed = decode_telephony_raw(&encoded, TelephonyCodec::Pcmu, 8_000).unwrap();
    assert_matches_whole_buffer(&streamed, &reference, "pcmu 8k");
}

/// The chunk sequence must be exactly `slice.chunks(n)` over the flat decode —
/// same samples, same boundaries — because the streaming recognizer's state
/// depends on the chunk cadence, so any drift here would change a transcript.
#[cfg(feature = "file-decode")]
#[test]
fn test_audio_chunks_match_flat_decode_chunked() {
    // 48k–120k samples of encode-plus-decode do not finish under Miri.
    // The short lengths still cross a chunk boundary.
    let lengths: &[usize] = if cfg!(miri) {
        &[1, 999, 2_000]
    } else {
        &[1, 999, 16_000, 16_001, 48_000, 120_000]
    };
    for &n in lengths {
        let src: Vec<f32> = (0..n)
            .map(|i| 0.4 * ((i as f32) * 0.017).sin() + 0.2 * ((i as f32) * 0.0031).sin())
            .collect();
        let wav = Bytes::from(encode_wav_pcm16(&src, 16000));
        let flat = decode_audio_bytes(&wav).expect("flat decode");
        for chunk in [16_000, 640, 7_000] {
            let mut chunks =
                AudioChunks::from_bytes(wav.clone(), chunk, None).expect("open chunks");
            for want in flat.chunks(chunk) {
                assert_eq!(
                    chunks.next_chunk().unwrap(),
                    Some(want),
                    "n={n} chunk={chunk}"
                );
            }
            assert!(chunks.next_chunk().unwrap().is_none());
            let total = chunks.total_16k_samples();
            assert_eq!(total, flat.len(), "n={n} chunk={chunk}");
        }
    }
}

/// An operator length limit still trips, and as the typed `AudioTooLong` so the
/// HTTP layer can answer 413 rather than a generic decode failure.
#[cfg(feature = "file-decode")]
#[test]
fn test_audio_chunks_honour_max_audio_secs() {
    // Five seconds natively. One second still exceeds the cap below, and it
    // finishes under Miri.
    let secs = if cfg!(miri) { 1 } else { 5 };
    let src = vec![0.1f32; 16_000 * secs];
    let wav = bytes::Bytes::from(encode_wav_pcm16(&src, 16000));
    // Unbounded: the whole clip streams.
    let mut ok = AudioChunks::from_bytes(wav.clone(), 16_000, None).expect("open");
    let mut total = 0;
    while let Some(c) = ok.next_chunk().expect("chunk") {
        total += c.len();
    }
    assert_eq!(total, src.len());

    // Bounded below the clip length: the budget trips during the pull.
    let cap = if cfg!(miri) { 0.25 } else { 1.0 };
    let mut capped = AudioChunks::from_bytes(wav, 16_000, Some(cap)).expect("open");
    let err = loop {
        match capped.next_chunk() {
            Ok(Some(_)) => continue,
            Ok(None) => panic!("clip must not drain under a limit shorter than itself"),
            Err(e) => break e,
        }
    };
    assert!(
        matches!(
            err.downcast_ref::<crate::error::GigasttError>(),
            Some(crate::error::GigasttError::AudioTooLong { .. })
        ),
        "expected a typed AudioTooLong, got: {err:#}"
    );
}

/// The streaming detector must agree with the batch pair
/// (`normalized_correlation` behind `is_dual_mono`) on both the value and, more
/// importantly, the *verdict*: it decides whether `channels=split` transcribes
/// two speakers or falls back to a mono mix, so a flip would change output.
#[test]
fn test_dual_mono_detector_matches_batch_correlation() {
    // Deterministic, no rand: a base signal plus independent-ish perturbations.
    // 40_000 samples with one-sample pushes is the native recurrence. Miri
    // checks the same recurrence on a shorter buffer.
    let n = if cfg!(miri) { 4_000 } else { 40_000 };
    let base: Vec<f32> = (0..n)
        .map(|i| 0.5 * ((i as f32) * 0.013).sin() + 0.2 * ((i as f32) * 0.0007).cos())
        .collect();
    let other: Vec<f32> = (0..n)
        .map(|i| 0.5 * ((i as f32) * 0.031 + 1.7).sin() - 0.3 * ((i as f32) * 0.0021).cos())
        .collect();

    let attenuated = base.iter().map(|v| v * 0.85).collect();
    let near_threshold = base
        .iter()
        .zip(&other)
        .map(|(l, r)| l * 0.9 + r * 0.1)
        .collect();
    let offset: Vec<_> = base.iter().map(|v| v + 0.7).collect();
    for (label, right) in [
        ("identical", base.clone()),
        ("attenuated", attenuated),
        ("mostly-same", near_threshold),
        ("independent", other),
        ("inverted", base.iter().map(|v| -v).collect()),
        ("right-silent", vec![0.; n]),
    ] {
        channels::check_dual_mono(label, base.clone(), right);
    }
    channels::check_dual_mono("both-silent", vec![0.; n], vec![0.; n]);
    channels::check_dual_mono("dc-offset", offset.clone(), offset);
}

#[test]
fn test_dual_mono_detector_empty_is_not_dual_mono() {
    let det = DualMonoDetector::new();
    assert!(!det.is_dual_mono());
    assert_eq!(det.correlation(), 0.0);
    // An empty push keeps it empty.
    let mut det = DualMonoDetector::new();
    det.push(&[], &[]);
    assert!(!det.is_dual_mono());
}

/// Mismatched block lengths count only the overlap, mirroring `is_dual_mono`'s
/// `min(len)` truncation.
#[test]
fn test_dual_mono_detector_uses_the_overlap_only() {
    let a = vec![0.3f32, -0.4, 0.5, 0.9, -0.1];
    let b = vec![0.3f32, -0.4, 0.5];
    let mut det = DualMonoDetector::new();
    det.push(&a, &b);
    let batch = crate::inference::audio::decode::normalized_correlation_for_test(&a[..3], &b);
    assert!((det.correlation() - batch).abs() < 1e-9);
}

#[cfg(feature = "file-decode")]
pub(in crate::inference::audio) use channels::stereo_wav;

/// The scan replaces "decode every channel of the whole file, then correlate".
/// Its verdict picks between transcribing two speakers and mixing to mono, so
/// it must match the batch answer exactly — checked at both a passthrough and a
/// resampling rate, on dual-mono and on genuine stereo.
#[cfg(feature = "file-decode")]
#[test]
fn test_scan_channels_matches_batch_dual_mono_verdict() {
    // 48 kHz resamples both channels. That sinc does not finish under Miri;
    // 16 kHz is the passthrough.
    let rates: &[u32] = if cfg!(miri) {
        &[16_000]
    } else {
        &[16_000, 48_000]
    };
    for &rate in rates {
        let n = if cfg!(miri) { 1_600 } else { rate as usize * 2 };
        let a: Vec<f32> = (0..n)
            .map(|i| 0.5 * ((i as f32) * 0.011).sin() + 0.15 * ((i as f32) * 0.0009).cos())
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| 0.45 * ((i as f32) * 0.029 + 0.9).sin())
            .collect();

        let attenuated: Vec<_> = a.iter().map(|v| v * 0.8).collect();
        for (label, right) in [
            ("identical", &a),
            ("attenuated", &attenuated),
            ("stereo", &b),
        ] {
            channels::check_scan(label, &a, right, rate);
        }
    }
}

/// Anything that is not exactly two channels is decided from the header, so the
/// scan must not need to decode — and must report the same fallback the
/// whole-buffer path chose.
#[cfg(feature = "file-decode")]
#[test]
fn test_scan_channels_non_stereo_is_header_only() {
    let mono = encode_wav_pcm16(&vec![0.2f32; 16_000], 16000);
    let scan = scan_channels(bytes::Bytes::from(mono), None).expect("scan mono");
    assert_eq!(scan.channels, 1);
    assert!(!scan.dual_mono);
    assert_eq!(scan.mono_fallback_reason(), Some("mono audio"));
}

#[cfg(feature = "file-decode")]
#[test]
fn test_channel_scan_fallback_reasons() {
    let r = |channels, dual_mono| {
        ChannelScan {
            channels,
            dual_mono,
        }
        .mono_fallback_reason()
    };
    assert_eq!(r(0, false), Some("no channels"));
    assert_eq!(r(1, false), Some("mono audio"));
    assert_eq!(r(2, true), Some("dual-mono audio"));
    assert_eq!(r(2, false), None);
    assert_eq!(r(6, false), Some("more than two channels"));
}

/// Run one process per case so `/usr/bin/time -v` reports comparable peak RSS.
/// Set GIGASTT_STEREO_BENCH_FILE to a fixture and GIGASTT_STEREO_BENCH_VAD to 0 or 1.
#[cfg(feature = "file-decode")]
#[test]
#[ignore = "manual container decode benchmark; requires an explicit fixture"]
fn benchmark_split_channel_decode() {
    channels::benchmark_decode();
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "Opus decoding is too slow under Miri")]
fn test_opus_preparation_reuses_one_channel_decode() {
    use super::super::opus::CHANNEL_DECODE_PASSES;
    let bytes = bytes::Bytes::from_static(include_bytes!(
        "../../../../tests/fixtures/opus/late_stereo.ogg"
    ));
    let expected = decode_audio_bytes_shared_channels(bytes.clone()).unwrap();
    assert!(
        is_dual_mono(&[expected[0][..8000].to_vec(), expected[1][..8000].to_vec(),]),
        "the opening half second alone would choose mono fallback"
    );
    // Between 1.25 and 1.75 seconds the source has 440 Hz on the left and
    // 710 Hz on the right. Count rising zero crossings to verify channel order.
    for (samples, expected_cycles) in expected.iter().zip([220, 355]) {
        let cycles = samples[20_000..28_000]
            .windows(2)
            .filter(|pair| pair[0] <= 0.0 && pair[1] > 0.0)
            .count();
        assert!(
            cycles.abs_diff(expected_cycles) <= 1,
            "expected {expected_cycles} cycles, got {cycles}"
        );
    }
    CHANNEL_DECODE_PASSES.with(|count| count.set(0));
    let prepared = prepare_channels_for_vad(bytes, None).unwrap();
    assert_eq!(
        prepared.scan,
        ChannelScan {
            channels: 2,
            dual_mono: false
        }
    );
    assert_eq!(prepared.decoded.unwrap(), expected);
    assert_eq!(CHANNEL_DECODE_PASSES.with(|count| count.get()), 1);
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "Opus decoding is too slow under Miri")]
fn test_opus_preparation_preserves_dual_mono_and_limits() {
    let bytes =
        bytes::Bytes::from_static(include_bytes!("../../../../tests/fixtures/opus/dual.ogg"));
    let expected = scan_channels(bytes.clone(), None).unwrap();
    assert!(expected.dual_mono);
    let prepared = prepare_channels_for_vad(bytes.clone(), None).unwrap();
    assert_eq!(prepared.scan, expected);
    assert!(prepared.decoded.is_none());
    for prepare in [false, true] {
        let error = if prepare {
            prepare_channels_for_vad(bytes.clone(), Some(0.01)).unwrap_err()
        } else {
            scan_channels(bytes.clone(), Some(0.01)).unwrap_err()
        };
        assert!(matches!(
            decode_error(error),
            crate::error::GigasttError::AudioTooLong { .. }
        ));
    }
    assert!(prepare_channels_for_vad(bytes::Bytes::from_static(b"not audio"), None).is_err());
    assert!(prepare_channels_for_vad(bytes.slice(..20), None).is_err());
}

#[cfg(feature = "file-decode")]
#[test]
fn test_vad_preparation_keeps_non_opus_scans_streaming() {
    let mono = bytes::Bytes::from(encode_wav_pcm16(&vec![0.2; 1600], 16000));
    // Non-stereo headers are still enough to choose fallback, regardless of budget.
    let prepared = prepare_channels_for_vad(mono, Some(0.001)).unwrap();
    assert_eq!(prepared.scan.channels, 1);
    assert!(prepared.decoded.is_none());
    let left: Vec<_> = (0..1600).map(|i| (i as f32 * 0.1).sin()).collect();
    let right: Vec<_> = (0..1600).map(|i| (i as f32 * 0.2).sin()).collect();
    let bytes = stereo_wav(&left, &right, 16000);
    let expected = scan_channels(bytes.clone(), None).unwrap();
    let prepared = prepare_channels_for_vad(bytes, None).unwrap();
    assert_eq!(prepared.scan, expected);
    assert!(!prepared.scan.dual_mono);
    assert!(
        prepared.decoded.is_none(),
        "streaming scan must not retain whole PCM"
    );
}
