//! AAC via syom. Fixtures are encoded in the test: the roundtrip proves the
//! gigastt wiring (resample, budget, probe, split). Independent FFmpeg fixtures
//! cover transport regressions; their provenance is recorded beside the files.

use super::*;

use crate::error::GigasttError;

fn sine(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| 0.3 * (i as f32 * step).sin()).collect()
}

fn mean_square(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
    sum / samples.len() as f64
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_adts_sine_survives_resample() {
    let pcm = sine(48_000, 0.05);
    let adts = syom::encode(&[&pcm], 48_000).expect("encode adts");
    let decoded = decode_audio_bytes(&adts).expect("decode adts");
    let expected = pcm.len() * 16_000 / 48_000;
    assert!(
        (expected / 2..expected + expected / 5).contains(&decoded.len()),
        "len {} vs about {expected}",
        decoded.len()
    );
    assert!(
        mean_square(&decoded) > 1e-3,
        "sine energy collapsed: {}",
        mean_square(&decoded)
    );
    // The encoder's iTunSMPB tag names the length. Raw ADTS does not.
    let tagged = probe_duration_bytes(bytes::Bytes::from(adts.clone()))
        .expect("probe tagged")
        .expect("iTunSMPB declares a duration");
    assert!((0.8..1.3).contains(&tagged), "tagged duration {tagged}");
    let raw = strip_id3(&adts);
    assert!(syom::sniff_aac(raw), "tag did not peel back to ADTS");
    assert!(
        probe_duration_bytes(bytes::Bytes::copy_from_slice(raw))
            .expect("probe raw")
            .is_none(),
        "untagged ADTS must not invent a duration"
    );
}

/// Drop one leading ID3v2.3/2.4 tag. The test fixture's ADTS starts there.
fn strip_id3(data: &[u8]) -> &[u8] {
    if data.len() < 10 || &data[..3] != b"ID3" || (data[3] != 3 && data[3] != 4) {
        return data;
    }
    if data[6..10].iter().any(|byte| byte & 0x80 != 0) {
        return data;
    }
    let body = (u32::from(data[6]) << 21)
        | (u32::from(data[7]) << 14)
        | (u32::from(data[8]) << 7)
        | u32::from(data[9]);
    let mut total = 10usize.saturating_add(body as usize);
    if data[5] & 0x10 != 0 {
        total = total.saturating_add(10);
    }
    data.get(total..).unwrap_or(data)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_m4a_file_matches_bytes_and_reports_duration() {
    let pcm = sine(48_000, 0.05);
    let m4a = syom::encode_with(&[&pcm], 48_000, &syom::EncodeOptions::m4a()).expect("encode m4a");
    let from_bytes = decode_audio_bytes(&m4a).expect("decode bytes");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tone.m4a");
    std::fs::write(&path, &m4a).expect("write m4a");
    let path = path.to_str().expect("utf8 path");
    let from_file = decode_audio_file(path).expect("decode file");
    assert_eq!(from_file, from_bytes);
    let secs = probe_duration_file(path)
        .expect("probe file")
        .expect("m4a declares a duration");
    assert!((0.8..1.3).contains(&secs), "duration {secs}");
    let from_buf = probe_duration_bytes(bytes::Bytes::from(m4a))
        .expect("probe bytes")
        .expect("m4a bytes declare a duration");
    assert!((secs - from_buf).abs() < 0.05, "{secs} vs {from_buf}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_stereo_split_keeps_distinct_channels() {
    let left = sine(48_000, 0.05);
    let right = sine(48_000, 0.13);
    let adts = syom::encode(&[&left, &right], 48_000).expect("encode stereo");
    let planes = decode_audio_bytes_shared_channels(bytes::Bytes::from(adts)).expect("split");
    assert_eq!(planes.len(), 2);
    assert_ne!(planes[0], planes[1]);
    assert!(mean_square(&planes[0]) > 1e-3);
    assert!(mean_square(&planes[1]) > 1e-3);
    let again = syom::encode(&[&left, &right], 48_000).expect("encode stereo again");
    let scan = scan_channels(bytes::Bytes::from(again), None).expect("scan");
    assert_eq!(scan.channels, 2);
    assert!(!scan.dual_mono);
    assert_eq!(scan.dual_mono, is_dual_mono(&planes));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_short_budget_is_audio_too_long() {
    let pcm = sine(48_000, 0.05);
    let adts = syom::encode(&[&pcm], 48_000).expect("encode adts");
    let err = decode_audio_bytes_shared_bounded(bytes::Bytes::from(adts), Some(0.05))
        .expect_err("50 ms cannot hold a second of audio");
    assert!(
        matches!(
            err.downcast_ref::<GigasttError>(),
            Some(GigasttError::AudioTooLong { .. })
        ),
        "{err:#}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_truncated_adts_errors() {
    let pcm = sine(48_000, 0.05);
    let adts = syom::encode(&[&pcm], 48_000).expect("encode adts");
    let cut = &adts[..adts.len().min(24)];
    assert!(decode_audio_bytes(cut).is_err());
}

#[test]
fn test_wav_and_id3_are_not_aac() {
    assert!(!syom::sniff_aac(b"ID3\x04\x00\x00\x00\x00\x00\x00"));
    let wav = make_wav_bytes(&[1000, -1000, 500, -500, 250, -250], 16_000);
    assert!(!syom::sniff_aac(&wav));
    let decoded = decode_audio_bytes(&wav).expect("wav still decodes");
    assert!(!decoded.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dropping_aac_windows_joins_the_decoder() {
    let pcm = sine(48_000, 0.05);
    let adts = syom::encode(&[&pcm], 48_000).expect("encode adts");
    let windows = crate::inference::audio::FileWindows::from_bytes(
        bytes::Bytes::from(adts),
        crate::inference::audio::WindowSpec::new(16_000 * 30, 16_000 * 24, 16_000 * 2),
        None,
    )
    .expect("open");
    drop(windows);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_aac_scan_checks_cancellation_between_frames() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let left = sine(48_000, 0.05);
    let right = sine(48_000, 0.13);
    let adts = syom::encode(&[&left, &right], 48_000).expect("encode stereo");
    let checks = AtomicUsize::new(0);
    let abort = || checks.fetch_add(1, Ordering::Relaxed) >= 3;
    let error = scan_channels_with_abort(bytes::Bytes::from(adts), None, Some(&abort))
        .expect_err("scan must stop between frames");
    assert!(matches!(decode_error(error), GigasttError::Cancelled));
    assert_eq!(checks.load(Ordering::Relaxed), 4);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_implicit_he_stereo_scan_uses_decoded_layout() {
    let left = sine(48_000, 0.05);
    let right = sine(48_000, 0.13);
    let options = syom::EncodeOptions::adts()
        .with_he_v2(true)
        .with_bitrate_bps(32_000);
    let adts = syom::encode_with(&[&left, &right], 48_000, &options).expect("encode HE v2");
    let data = bytes::Bytes::from(adts);
    let planes = decode_audio_bytes_shared_channels(data.clone()).expect("split HE v2");
    let scan = scan_channels(data, None).expect("scan HE v2");
    assert_eq!(planes.len(), 2);
    assert_eq!(scan.channels, planes.len());
    assert_eq!(scan.dual_mono, is_dual_mono(&planes));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_standard_itunsmpb_adts_trims_normal_decode() {
    // 8193 source samples, one LC priming frame (1024), and the last
    // frame's padding (1023). Construct the standard tag independently of
    // syom's encoder metadata writer; the reserved first field is zero.
    let pcm = sine(8193, 0.05);
    let encoded = syom::encode_with(
        &[&pcm],
        16_000,
        &syom::EncodeOptions::adts().with_bitrate_bps(48_000),
    )
    .expect("encode ADTS");
    let raw = strip_id3(&encoded);
    let body = b"\x03iTunSMPB\x00 00000000 00000400 000003FF 0000000000002001";
    assert!(body.len() + 10 < 128);
    let mut tagged = b"ID3\x04\x00\x00\x00\x00\x00".to_vec();
    tagged.push((body.len() + 10) as u8);
    tagged.extend_from_slice(b"TXXX\x00\x00\x00");
    tagged.push(body.len() as u8);
    tagged.extend_from_slice(&[0, 0]);
    tagged.extend_from_slice(body);
    tagged.extend_from_slice(raw);

    let decoded = decode_audio_bytes(&tagged).expect("decode tagged ADTS");
    assert_eq!(decoded.len(), pcm.len());
    assert_eq!(
        probe_duration_bytes(bytes::Bytes::copy_from_slice(&tagged)).expect("probe bytes"),
        Some(pcm.len() as f64 / 16_000.0)
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tagged.aac");
    std::fs::write(&path, tagged).expect("write tagged ADTS");
    let path = path.to_str().expect("UTF-8 path");
    assert_eq!(decode_audio_file(path).expect("decode file"), decoded);
    // Exact tag validity requires the complete coded frame grid. A file
    // duration probe deliberately remains bounded rather than reading it.
    assert_eq!(probe_duration_file(path).expect("probe file"), None);
}

#[test]
fn test_ffmpeg_fractional_movie_clock_m4a_normal_decode() {
    let data = include_bytes!("../../../../tests/fixtures/aac/fractional-44100.m4a");
    // Independent FFmpeg fixture: 123 ms edit on a 1 kHz movie clock,
    // 44.1 kHz output rate. The presentation edit rounds down to 5424 samples.
    let duration = 5424.0 / 44_100.0;
    let bytes_duration = probe_duration_bytes(bytes::Bytes::from_static(data))
        .expect("probe fractional edit bytes")
        .expect("duration available");
    assert!((bytes_duration - duration).abs() < 1e-12);
    let decoded = decode_audio_bytes(data).expect("decode fractional edit");
    assert!(decoded.len().abs_diff(5424 * 16_000 / 44_100) <= 1);
    assert!(mean_square(&decoded) > 1e-4);

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("fractional.m4a");
    std::fs::write(&path, data).expect("write fixture");
    let path = path.to_str().expect("UTF-8 path");
    assert_eq!(decode_audio_file(path).expect("decode file"), decoded);
    let file_duration = probe_duration_file(path)
        .expect("probe file")
        .expect("duration available");
    assert!((file_duration - duration).abs() < 1e-12);
}
