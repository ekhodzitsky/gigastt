use super::*;
#[cfg(feature = "file-decode")]
mod fixtures;
#[cfg(feature = "file-decode")]
mod passthrough;
#[cfg(feature = "file-decode")]
use crate::error::GigasttError;
#[cfg(feature = "file-decode")]
use fixtures::*;

#[cfg(feature = "file-decode")]
#[test]
fn test_g726_wave_matches_independent_reference_and_streaming() {
    for (encoded, reference) in G726 {
        // Both signals use the same production resampler; the reference PCM
        // was decoded independently by FFmpeg, never by the updated library.
        let expected = decode_audio_bytes(reference).unwrap();
        // Even the 2-bit fixture must cross the decoder's 4096-byte input
        // block; the 3- and 5-bit rates also exercise carried partial bytes.
        assert!(expected.len() > 32_768, "fixture must cross decode blocks");
        let actual = decode_audio_bytes(encoded).unwrap();
        assert!(!actual.is_empty());
        assert_eq!(actual, expected);
        assert_eq!(stream(encoded, None).unwrap(), expected);
        let error = stream(encoded, Some(0.05)).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<GigasttError>(),
            Some(GigasttError::AudioTooLong { .. })
        ));
    }
}

#[cfg(feature = "file-decode")]
#[test]
fn test_wave_ambiguous_0064_is_rejected_in_both_decode_paths() {
    // A 32 kbit/s header could mean G.726; interpreting it as G.722 would
    // silently return the wrong signal. Valid 64 kbit/s aliases are covered
    // by test_decode_audio_bytes_g722_wav_fallback.
    let wav = make_compressed_wav(0x0064, 8000, 4000, &[0x55; 80]);
    for result in [decode_audio_bytes(&wav), stream(&wav, None)] {
        assert!(result.is_err(), "ambiguous codec must not be guessed");
    }
}

#[test]
fn test_telephony_codec_from_name() {
    use TelephonyCodec::*;
    for (name, codec) in [
        ("pcmu", Pcmu),
        ("PCMU", Pcmu),
        ("ulaw", Pcmu),
        ("pcma", Pcma),
        ("alaw", Pcma),
        ("G722", G722),
    ] {
        assert_eq!(TelephonyCodec::from_name(name), Some(codec));
    }
    for unknown in ["g729", ""] {
        assert_eq!(TelephonyCodec::from_name(unknown), None);
    }
}

#[test]
fn test_telephony_codec_validate_sample_rate() {
    assert!(TelephonyCodec::Pcmu.validate_sample_rate(8000).is_ok());
    assert!(TelephonyCodec::Pcma.validate_sample_rate(16000).is_ok());
    assert!(TelephonyCodec::Pcma.validate_sample_rate(48000).is_ok());
    assert!(TelephonyCodec::Pcmu.validate_sample_rate(7999).is_err());
    assert!(TelephonyCodec::Pcma.validate_sample_rate(48001).is_err());
    // G.722 decodes to 16 kHz natively; 8000 is the SDP clock-rate alias.
    assert!(TelephonyCodec::G722.validate_sample_rate(8000).is_ok());
    assert!(TelephonyCodec::G722.validate_sample_rate(16000).is_ok());
    assert!(TelephonyCodec::G722.validate_sample_rate(44100).is_err());
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_decode_telephony_raw_pcmu_roundtrip() {
    let source = test_tone_8k(8000);
    let mut encoder = audio_codec::pcmu::PcmuEncoder::new();
    let encoded = encode_telephony(&mut encoder, &source);
    assert_eq!(encoded.len(), source.len(), "G.711 is one byte per sample");
    let decoded = decode_telephony_raw(&encoded, TelephonyCodec::Pcmu, 8000).unwrap();
    // Resampled 8k → 16k: roughly double, minus the FIR delay slack.
    assert!(
        decoded.len() > 12_000 && decoded.len() <= 16_000,
        "unexpected decoded length {}",
        decoded.len()
    );
    assert_pcmu_quality(&source, &decoded);
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_decode_telephony_raw_pcma_roundtrip() {
    let source = test_tone_8k(8000);
    let mut encoder = audio_codec::pcma::PcmaEncoder::new();
    let encoded = encode_telephony(&mut encoder, &source);
    let decoded = decode_telephony_raw(&encoded, TelephonyCodec::Pcma, 8000).unwrap();
    assert!(decoded.len() > 12_000 && decoded.len() <= 16_000);
    assert!(decoded.iter().all(|s| s.is_finite()));
}

#[cfg(feature = "file-decode")]
#[test]
fn test_decode_telephony_raw_g722_roundtrip() {
    // 1 s of 16 kHz tone natively; G.722 output stays at its native 16 kHz.
    // Miri uses a tenth of a second. The QMF delay and the RMSE bound are the
    // same either way.
    let (source, encoded) = g722_tone();
    assert_eq!(encoded.len(), source.len() / 2, "64 kbit/s over 16 kHz");
    let decoded = decode_telephony_raw(&encoded, TelephonyCodec::G722, 8000).unwrap();
    assert_eq!(decoded.len(), source.len(), "G.722 stays at native 16 kHz");
    // ADPCM roundtrip: compare against the source at the best lag (the
    // codec's QMF bank delays the output by a few samples).
    let source_f32: Vec<f32> = source.iter().map(|&s| f32::from(s) / 32768.0).collect();
    let rmse = best_lag_rmse(&decoded, &source_f32, 64);
    assert!(rmse < 0.05, "G.722 roundtrip best-lag RMSE {rmse}");
}

#[cfg(feature = "file-decode")]
#[test]
fn test_decode_telephony_raw_empty_errors() {
    assert!(decode_telephony_raw(&[], TelephonyCodec::Pcmu, 8000).is_err());
    assert!(decode_telephony_raw(&[], TelephonyCodec::G722, 16000).is_err());
}

#[cfg(feature = "file-decode")]
#[test]
fn test_decode_telephony_raw_invalid_rate_errors() {
    let payload = vec![0xFFu8; 160];
    assert!(decode_telephony_raw(&payload, TelephonyCodec::Pcmu, 4000).is_err());
    assert!(decode_telephony_raw(&payload, TelephonyCodec::G722, 44100).is_err());
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_decode_audio_bytes_g711_alaw_wav() {
    check_g711_wave(0x0006, audio_codec::pcma::PcmaEncoder::new());
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_decode_audio_bytes_g711_mulaw_wav() {
    check_g711_wave(0x0007, audio_codec::pcmu::PcmuEncoder::new());
}

#[cfg(feature = "file-decode")]
#[test]
fn test_decode_audio_bytes_g722_wav_fallback() {
    // G.722-in-WAV (tags 0x0064 / 0x0065 / 0x028F) is decoded by ryf
    // and produces 2 samples per encoded byte at native 16 kHz.
    // One second natively. A tenth of a second is the same codec path under Miri.
    let (source, encoded) = g722_tone();
    for tag in [0x0064u16, 0x0065, 0x028F] {
        let wav = make_compressed_wav(tag, 16000, 8000, &encoded);
        let decoded = decode_audio_bytes(&wav)
            .unwrap_or_else(|e| panic!("G.722 WAV (tag {tag:#06x}) must decode via ryf: {e}"));
        assert_eq!(
            decoded.len(),
            source.len(),
            "G.722 WAV must decode to native 16 kHz (tag {tag:#06x})"
        );
    }
}

#[cfg(feature = "file-decode")]
#[test]
fn test_wave_g722_malformed_inputs() {
    // Not RIFF at all → symphonia rejects it as an unsupported container.
    assert!(decode_audio_bytes(b"not a wave file").is_err());
    // PCM WAV still decodes.
    let pcm_wav = make_wav_bytes(&[0i16; 32], 16000);
    assert!(decode_audio_bytes(&pcm_wav).is_ok());
    // G.722 tag but no data chunk → error, not a panic.
    let mut header_only = make_compressed_wav(0x0064, 16000, 8000, &[]);
    header_only.truncate(38); // strip the data chunk header + payload
    assert!(
        decode_audio_bytes(&header_only).is_err(),
        "G.722 WAV with no data chunk must error"
    );
    // Truncated data payload must decode the bytes present, not panic.
    let mut enc = audio_codec::g722::G722Encoder::new();
    let encoded = encode_telephony(&mut enc, &[0i16; 320]);
    let mut wav = make_compressed_wav(0x0064, 16000, 8000, &encoded);
    wav.truncate(wav.len() - 3);
    assert!(
        decode_audio_bytes(&wav).is_ok(),
        "truncated G.722 data must not panic"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "fixed-point G.722 compared with ffmpeg; numeric, runs natively"
)]
#[cfg(feature = "file-decode")]
fn test_decode_audio_bytes_g722_wav_ffmpeg_fixture_matches_reference() {
    let (ours, reference) = g722_reference();
    assert_g722_reference(&ours, &reference);
}

#[cfg(feature = "file-decode")]
#[test]
fn test_encode_wav_pcm16_roundtrip() {
    let n = if cfg!(miri) { 2_000 } else { 16_000 };
    let source: Vec<f32> = (0..n).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();
    let wav = encode_wav_pcm16(&source, 16000);
    let decoded = decode_audio_bytes(&wav).unwrap();
    assert_eq!(decoded.len(), source.len());
    for (a, b) in decoded.iter().zip(source.iter()) {
        assert!((a - b).abs() < 1e-3, "PCM16 roundtrip drift: {a} vs {b}");
    }
}

#[cfg(feature = "file-decode")]
#[test]
fn test_encode_wav_pcm16_clamps_and_sanitizes() {
    let samples = [2.0f32, -2.0, f32::NAN, 0.5];
    let wav = encode_wav_pcm16(&samples, 16000);
    let decoded = decode_audio_bytes(&wav).unwrap();
    assert!((decoded[0] - 1.0).abs() < 1e-3, "must clamp to +1");
    assert!((decoded[1] + 1.0).abs() < 1e-3, "must clamp to -1");
    assert!(decoded[2].abs() < 1e-3, "NaN must become silence");
    assert!((decoded[3] - 0.5).abs() < 1e-3);
}

#[cfg(feature = "file-decode")]
#[test]
fn test_in_place_pcm16_precision_matches_wav_for_every_code_and_edges() {
    let mut samples: Vec<f32> = (i16::MIN..=i16::MAX)
        .map(|code| f32::from(code) / 32768.0 + 0.25 / 32768.0)
        .collect();
    samples.extend([
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -2.0,
        2.0,
    ]);
    let expected = decode_audio_bytes(&encode_wav_pcm16(&samples, 16000)).unwrap();
    quantize_wav_pcm16_in_place(&mut samples);
    assert_eq!(
        samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
    );
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_raw_budget_uses_audio_rate_and_exact_sample_boundaries() {
    for (codec, rate, bytes_per_second) in [
        (TelephonyCodec::Pcmu, 8000, 8000),
        (TelephonyCodec::Pcma, 8000, 8000),
        (TelephonyCodec::Pcmu, 16000, 16000),
        (TelephonyCodec::Pcma, 11025, 11025),
        (TelephonyCodec::Pcma, 48000, 48000),
        (TelephonyCodec::G722, 8000, 8000),
        (TelephonyCodec::G722, 16000, 8000),
    ] {
        let decode = |length, limit| {
            decode_telephony_raw_bounded_with_abort(
                &vec![0xff; length],
                codec,
                rate,
                Some(limit),
                None,
            )
        };
        let legacy = decode_telephony_raw(&vec![0xff; bytes_per_second], codec, rate).unwrap();
        assert_eq!(decode(bytes_per_second, 1.0).unwrap(), legacy);
        for (length, limit) in [
            (bytes_per_second + 1, 1.0),
            (bytes_per_second, f64::from_bits(1.0f64.to_bits() - 1)),
        ] {
            let error = decode(length, limit).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<GigasttError>(),
                Some(GigasttError::AudioTooLong { .. })
            ));
        }
        // G.722 emits two 16 kHz samples per byte even with an 8 kHz RTP clock.
        if codec == TelephonyCodec::G722 {
            assert!(decode(1, 1.0 / 16000.0).is_err());
            assert_eq!(decode(1, 2.0 / 16000.0).unwrap().len(), 2);
        }
    }
}

#[cfg(feature = "file-decode")]
#[test]
fn test_raw_budget_rejects_before_codec_and_preserves_disabled_limit_semantics() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let checks = AtomicUsize::new(0);
    let abort = || {
        checks.fetch_add(1, Ordering::Relaxed);
        false
    };
    let result = decode_telephony_raw_bounded_with_abort(
        &[0xff; 1000],
        TelephonyCodec::Pcmu,
        16000,
        Some(0.001),
        Some(&abort),
    );
    assert!(result.is_err());
    // No post-codec checkpoint was reached: ryf rejects the known frame count
    // before materializing decoded PCM.
    assert_eq!(checks.load(Ordering::Relaxed), 1);
    for limit in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        assert_eq!(
            decode_telephony_raw_bounded_with_abort(
                &[0xff; 100],
                TelephonyCodec::Pcmu,
                16000,
                limit,
                None
            )
            .unwrap()
            .len(),
            100
        );
    }
}

#[cfg(feature = "file-decode")]
#[test]
#[cfg_attr(miri, ignore = "rubato sinc resampler is too slow under Miri")]
fn test_raw_decode_cancels_before_codec_and_between_resampling_stages() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for stop in 0..=4 {
        let checks = AtomicUsize::new(0);
        let abort = || checks.fetch_add(1, Ordering::Relaxed) >= stop;
        let error = decode_telephony_raw_bounded_with_abort(
            &vec![0xff; 150_000],
            TelephonyCodec::Pcmu,
            8000,
            None,
            Some(&abort),
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<GigasttError>(),
            Some(GigasttError::Cancelled)
        ));
    }
    let error = decode_telephony_raw_bounded_with_abort(
        &[],
        TelephonyCodec::Pcmu,
        1,
        Some(0.001),
        Some(&|| true),
    )
    .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<GigasttError>(),
        Some(GigasttError::Cancelled)
    ));
}

#[cfg(feature = "file-decode")]
#[test]
fn test_fixture_mulaw_encoder_preserves_independent_codepoints() {
    let (pcm, canonical) = mulaw_codepoints();
    let encoded = encode_telephony(&mut audio_codec::pcmu::PcmuEncoder::new(), &pcm);
    assert_eq!(
        encoded, canonical,
        "fixture encoder changed canonical levels"
    );

    let codes: Vec<u8> = (0..=u8::MAX).collect();
    let samples: Vec<f32> = pcm.iter().map(|&x| f32::from(x) / 32768.0).collect();
    let expected = resample(&samples, SampleRate(8000), SampleRate(16000)).unwrap();
    assert_eq!(
        decode_telephony_raw(&codes, TelephonyCodec::Pcmu, 8000).unwrap(),
        expected
    );
}
