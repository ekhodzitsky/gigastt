//! Default AAC presentation and container compatibility across decode routes.
use super::*;
use crate::error::GigasttError;

#[test]
fn test_aac_matroska_remains_supported() {
    let data = include_bytes!("../../../../tests/fixtures/aac/speech.mka");
    let decoded = decode_audio_bytes(data).expect("AAC in Matroska must retain its decoder");
    assert!(decoded.len() > 3 * 16_000);

    let shared = bytes::Bytes::from_static(data);
    assert_eq!(scan_channels(shared.clone(), None).unwrap().channels, 1);
    assert_eq!(
        decode_audio_bytes_shared_channels(shared).unwrap(),
        vec![decoded.clone()]
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("speech.mka");
    std::fs::write(&path, data).expect("write fixture");
    let path = path.to_str().expect("utf8 path");
    assert_eq!(
        decode_audio_file(path).expect("decode Matroska file"),
        decoded
    );
    assert_eq!(load_audio_channels(path).unwrap(), vec![decoded]);
}

#[test]
fn test_mp3_in_mp4_remains_supported() {
    let data = include_bytes!("../../../../tests/fixtures/aac/mp3.mp4");
    let decoded = decode_audio_bytes(data).expect("MP4 demux must retain non-AAC audio");
    assert!(
        probe_duration_bytes(bytes::Bytes::from_static(data))
            .unwrap()
            .is_some()
    );
    assert!(decoded.len() > 3 * 16_000);
    let shared = bytes::Bytes::from_static(data);
    assert_eq!(
        scan_channels(shared.clone(), None)
            .expect("scan MP3 in MP4")
            .channels,
        1
    );
    assert_eq!(
        decode_audio_bytes_shared_channels(shared)
            .expect("split MP3 in MP4")
            .len(),
        1
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("speech.mp4");
    std::fs::write(&path, data).expect("write fixture");
    assert!(
        probe_duration_file(path.to_str().expect("utf8 path"))
            .expect("probe MP3 file")
            .is_some()
    );
}

#[test]
fn test_aac_split_checks_cancellation_between_frames() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let checks = AtomicUsize::new(0);
    let abort = || checks.fetch_add(1, Ordering::Relaxed) >= 3;
    let data =
        bytes::Bytes::from_static(include_bytes!("../../../../tests/fixtures/aac/speech.m4a"));
    let error = decode_audio_bytes_shared_channels_bounded_with_abort(data, None, Some(&abort))
        .map(|_| ())
        .expect_err(
            "cancellation must be observed during AAC decode, not only after the whole file",
        );
    assert!(matches!(decode_error(error), GigasttError::Cancelled));
    assert_eq!(checks.load(Ordering::Relaxed), 4);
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
    let energy: f64 = decoded.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
    assert!(energy / decoded.len() as f64 > 1e-4);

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

#[test]
fn test_matroska_aac_crc_and_crc_free_public_paths_match() {
    let original = include_bytes!("../../../../tests/fixtures/aac/speech.mka");
    let strict = include_bytes!("../../../../tests/fixtures/aac/speech-unlace.mka");
    let expected = decode_audio_bytes(original).unwrap();
    assert_eq!(expected.len(), 64_511);
    let dir = tempfile::tempdir().unwrap();
    for (index, data) in [original.as_slice(), strict.as_slice()]
        .into_iter()
        .enumerate()
    {
        let shared = bytes::Bytes::copy_from_slice(data);
        let actual = decode_audio_bytes(data).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(
            decode_audio_bytes_shared_channels(shared.clone()).unwrap(),
            vec![expected.clone()]
        );
        assert_eq!(scan_channels(shared.clone(), None).unwrap().channels, 1);
        let path = dir.path().join(format!("{index}.mka"));
        std::fs::write(&path, data).unwrap();
        let path = path.to_str().unwrap();
        assert_eq!(decode_audio_file(path).unwrap(), expected);
        assert_eq!(probe_duration_file(path).unwrap(), None);
        assert_eq!(probe_duration_bytes(shared.clone()).unwrap(), None);
        let error =
            decode_audio_bytes_shared_channels_bounded_with_abort(shared.clone(), Some(0.1), None)
                .unwrap_err();
        assert!(matches!(
            decode_error(error),
            GigasttError::AudioTooLong { .. }
        ));
        let error =
            decode_audio_bytes_shared_channels_bounded_with_abort(shared, None, Some(&|| true))
                .unwrap_err();
        assert!(matches!(decode_error(error), GigasttError::Cancelled));
    }
}

#[test]
fn test_matroska_aac_invalid_crc_public_paths_fail() {
    let original = include_bytes!("../../../../tests/fixtures/aac/speech.mka");
    let dir = tempfile::tempdir().unwrap();
    for offset in [57, 218, 296, 382, 632, 33924] {
        let mut data = original.to_vec();
        assert_eq!(&data[offset..offset + 2], &[0xbf, 0x84]);
        data[offset + 2] ^= 1;
        let shared = bytes::Bytes::copy_from_slice(&data);
        assert!(decode_audio_bytes(&data).is_err());
        assert!(decode_audio_bytes_shared_channels(shared.clone()).is_err());
        // A mono layout scan intentionally returns early, so it cannot
        // certify CRCs beyond the part of the stream that it consumed.
        if offset < 382 {
            assert!(scan_channels(shared, None).is_err());
        }
        let path = dir.path().join(format!("{offset}.mka"));
        std::fs::write(&path, data).unwrap();
        assert!(decode_audio_file(path.to_str().unwrap()).is_err());
    }
}
