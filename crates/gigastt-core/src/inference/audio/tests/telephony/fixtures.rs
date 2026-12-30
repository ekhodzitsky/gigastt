//! Encoded telephony fixtures and reference signals.
use super::*;
use crate::inference::audio::pcm_source::{ChannelSelect, PcmSource};
use bytes::Bytes;

pub(super) const G726: [(&[u8], &[u8]); 4] = [
    (
        include_bytes!("../../../../../tests/fixtures/telephony/g726_16k.wav"),
        include_bytes!("../../../../../tests/fixtures/telephony/g726_16k_reference.wav"),
    ),
    (
        include_bytes!("../../../../../tests/fixtures/telephony/g726_24k.wav"),
        include_bytes!("../../../../../tests/fixtures/telephony/g726_24k_reference.wav"),
    ),
    (
        include_bytes!("../../../../../tests/fixtures/telephony/g726_32k.wav"),
        include_bytes!("../../../../../tests/fixtures/telephony/g726_32k_reference.wav"),
    ),
    (
        include_bytes!("../../../../../tests/fixtures/telephony/g726_40k.wav"),
        include_bytes!("../../../../../tests/fixtures/telephony/g726_40k_reference.wav"),
    ),
];

pub(super) fn stream(wav: &[u8], limit: Option<f64>) -> anyhow::Result<Vec<f32>> {
    PcmSource::from_bytes(Bytes::copy_from_slice(wav), limit, ChannelSelect::Mono)?
        .drain_to_vec(None)
}

pub(super) fn g722_tone() -> (Vec<i16>, Vec<u8>) {
    let n = if cfg!(miri) { 1_600 } else { 16_000 };
    let source: Vec<i16> = (0..n)
        .map(|i| ((i as f32 * 0.03).sin() * 10000.0) as i16)
        .collect();
    let mut encoder = audio_codec::g722::G722Encoder::new();
    let encoded = encode_telephony(&mut encoder, &source);
    (source, encoded)
}

pub(super) fn check_g711_wave(tag: u16, mut encoder: impl audio_codec::Encoder) {
    let source = test_tone_8k(8000);
    let encoded = encode_telephony(&mut encoder, &source);
    let wav = make_compressed_wav(tag, 8000, 8000, &encoded);
    let decoded = decode_audio_bytes(&wav).unwrap();
    assert!(
        decoded.len() > 12_000 && decoded.len() <= 16_000,
        "unexpected decoded length {}",
        decoded.len()
    );
    assert!(decoded.iter().all(|s| s.is_finite()));
}

pub(super) fn g722_reference() -> (Vec<f32>, Vec<f32>) {
    let wav = include_bytes!("../../../../../tests/fixtures/telephony/g722_tone.wav");
    let reference_pcm =
        include_bytes!("../../../../../tests/fixtures/telephony/g722_tone_ffmpeg.pcm");
    let ours = decode_audio_bytes(wav).expect("ffmpeg G.722 WAV must decode");
    let reference: Vec<f32> = reference_pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
        .collect();

    (ours, reference)
}

pub(super) fn assert_pcmu_quality(source: &[i16], decoded: &[f32]) {
    // G.711 is lossy but near-transparent: compare against the source
    // (resampled) with a loose bound instead of the raw encoded bytes.
    let expected = resample(
        &source
            .iter()
            .map(|&s| f32::from(s) / 32768.0)
            .collect::<Vec<_>>(),
        SampleRate(8000),
        SampleRate(16000),
    )
    .unwrap();
    let n = decoded.len().min(expected.len());
    let mse: f64 = decoded[..n]
        .iter()
        .zip(&expected[..n])
        .map(|(a, b)| f64::from((a - b) * (a - b)))
        .sum::<f64>()
        / n as f64;
    assert!(
        mse.sqrt() < 0.02,
        "G.711 μ-law roundtrip RMSE {}",
        mse.sqrt()
    );
}

pub(super) fn assert_g722_reference(ours: &[f32], reference: &[f32]) {
    // Independent-reference verification: `g722_tone.wav` was ENCODED by
    // ffmpeg (libavcodec G.722, tag 0x028F) and `g722_tone_ffmpeg.pcm` is
    // ffmpeg's own DECODE of it (see scripts/fixtures/generate_telephony_fixtures.sh).
    // Our ryf G.722 decode is compared against ffmpeg's decode, so the
    // fixed-point port is validated against a second implementation rather
    // than against itself. Tolerance: RMSE below 1% of full scale.

    assert_eq!(
        ours.len(),
        reference.len(),
        "sample count must match ffmpeg's decode exactly"
    );
    let mse: f64 = ours
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| {
            let d = f64::from(a - b);
            d * d
        })
        .sum::<f64>()
        / ours.len() as f64;
    assert!(
        mse.sqrt() < 0.01,
        "G.722 decode diverged from ffmpeg reference: RMSE {}",
        mse.sqrt()
    );
}

pub(super) fn mulaw_codepoints() -> (Vec<i16>, Vec<u8>) {
    // FFmpeg decoded every mu-law byte (0..=255) into this independent PCM
    // reference. Both zero codes decode to zero, whose canonical encoding is FF.
    let reference =
        include_bytes!("../../../../../tests/fixtures/telephony/pcmu_codepoints_ffmpeg.pcm");
    assert_eq!(reference.len(), 256 * 2);
    let pcm: Vec<i16> = reference
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| i16::from_le_bytes(pair))
        .collect();
    let canonical: Vec<u8> = (0..=u8::MAX)
        .map(|code| if code == 0x7f { 0xff } else { code })
        .collect();

    (pcm, canonical)
}
