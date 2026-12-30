mod fixtures;

use super::super::decode::{
    decode_audio_bytes, decode_audio_bytes_shared, decode_audio_bytes_shared_channels,
    decode_audio_file, load_audio_channels,
};
use super::super::pcm_source::PcmSource;
use super::*;
use bytes::Bytes;
use fixtures::{document, document_with_tracks, opus_tracks};
use std::io::Cursor;

fn audio_file(suffix: &str, data: &[u8]) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::with_suffix(suffix).unwrap();
    std::io::Write::write_all(&mut file, data).unwrap();
    file
}

#[test]
fn signed_padding_spans_laces_before_stream_pre_skip() {
    let mut positive = (0..2880).map(|x| x as f32).collect::<Vec<_>>();
    let mut skip = 312;
    trim_block(&mut positive, 1, 30_000_000, &mut skip).unwrap();
    assert_eq!(positive, (312..1440).map(|x| x as f32).collect::<Vec<_>>());
    let mut negative = (0..2880).map(|x| x as f32).collect::<Vec<_>>();
    let mut skip = 312;
    trim_block(&mut negative, 1, -30_000_000, &mut skip).unwrap();
    assert_eq!(negative, (1752..2880).map(|x| x as f32).collect::<Vec<_>>());
}

#[test]
fn pre_skip_carries_across_blocks_and_impossible_padding_fails() {
    let mut skip = 1200;
    let mut first = vec![1.0; 960];
    trim_block(&mut first, 1, 0, &mut skip).unwrap();
    assert!(first.is_empty());
    assert_eq!(skip, 240);
    let mut second = vec![2.0; 960];
    trim_block(&mut second, 1, 0, &mut skip).unwrap();
    assert_eq!(second.len(), 720);
    assert_eq!(skip, 0);
    assert!(trim_block(&mut second, 1, 1_000_000_000, &mut skip).is_err());
    assert!(trim_block(&mut second, 1, 1, &mut skip).is_err());
}

#[test]
fn native_filewindows_laced_trim_window_tail_and_channels() {
    use super::super::stream::{FileWindows, PcmWindows, WindowSpec};
    for stereo in [false, true] {
        for padding in [30_000_000, -30_000_000, 0] {
            let data = Bytes::from(document(40, padding, 312, stereo));
            let full = decode_audio_bytes_shared(data.clone()).unwrap();
            let expected_48k =
                40 * (2880 - (padding.unsigned_abs() as usize * 48000 / 1_000_000_000)) - 312;
            assert!((full.len() as isize - (expected_48k / 3) as isize).abs() <= 2);
            let spec = WindowSpec::new(4000, 4000, 1280);
            let mut windows = FileWindows::from_bytes(data, spec, None).unwrap();
            let mut count = 0;
            while let Some(window) = windows.next_window().unwrap() {
                assert_eq!(
                    window.samples,
                    &full[window.start_sample..window.start_sample + window.samples.len()]
                );
                assert!(window.samples.len() <= 4000);
                count += 1;
            }
            assert!(count > 1);
            assert_eq!(windows.total_16k_samples(), full.len());
        }
    }
}

#[test]
fn native_filewindows_budget_abort_and_truncated_tail_fail() {
    let data = Bytes::from(document(50, 0, 312, false));
    let open = || PcmSource::from_bytes(data.clone(), None, ChannelSelect::Mono).unwrap();
    let bounded = PcmSource::from_bytes(data.clone(), Some(0.1), ChannelSelect::Mono).unwrap();
    assert!(bounded.drain_to_vec(None).is_err());
    assert!(open().drain_to_vec(Some(&|| true)).is_err());
    let polls = std::sync::atomic::AtomicUsize::new(0);
    let abort = || polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 8;
    assert!(open().drain_to_vec(Some(&abort)).is_err());
    assert!(polls.load(std::sync::atomic::Ordering::Relaxed) >= 8);
    let truncated = data.slice(..data.len() - 1);
    assert!(
        PcmSource::from_bytes(truncated, None, ChannelSelect::Mono)
            .unwrap()
            .drain_to_vec(None)
            .is_err()
    );
}

#[test]
fn source_has_duration_independent_retention_and_midstream_abort() {
    let mut source = UnlaceSource::probe(Cursor::new(document(2000, 0, 312, false)), None)
        .unwrap()
        .unwrap();
    let mut count = 0;
    while source.next_block(None).unwrap().is_some() {
        assert!(source.block.capacity() <= 5760);
        count += 1;
    }
    assert_eq!(count, 2000);
    let mut source = UnlaceSource::probe(Cursor::new(document(3, 0, 312, false)), None)
        .unwrap()
        .unwrap();
    source.next_block(None).unwrap();
    assert!(source.next_block(Some(&|| true)).is_err());
}

#[test]
fn strict_metadata_rejections_and_all_entrypoints_agree() {
    for (data, reason) in [
        (
            &include_bytes!("../../../../tests/fixtures/opus/opus_sf16.webm")[..],
            "InputRateMismatch",
        ),
        (
            &include_bytes!("../../../../tests/fixtures/opus/opus_tone_webm_live.webm")[..],
            "PaddingExceedsDuration",
        ),
    ] {
        let file = audio_file(".webm", data);
        for error in [
            decode_audio_bytes(data).unwrap_err(),
            decode_audio_bytes_shared_channels(Bytes::copy_from_slice(data)).unwrap_err(),
            decode_audio_file(file.path().to_str().unwrap()).unwrap_err(),
        ] {
            assert!(format!("{error:#}").contains(reason), "{error:#}");
        }
    }
    let data = Bytes::from(document(40, 30_000_000, 312, true));
    let mono = decode_audio_bytes(&data).unwrap();
    let split = decode_audio_bytes_shared_channels(data.clone()).unwrap();
    assert_eq!(split.len(), 2);
    assert!(split.iter().all(|c| c.len() == mono.len()));
    let file = audio_file(".webm", &data);
    assert_eq!(
        decode_audio_file(file.path().to_str().unwrap()).unwrap(),
        mono
    );
}

#[test]
fn live_unknown_size_clean_eof_and_truncated_payload_are_distinct() {
    let finite = document(4, 0, 312, false);
    let expected = decode_audio_bytes(&finite).unwrap();
    let mut live = finite.clone();
    for id in [[0x18, 0x53, 0x80, 0x67], [0x1f, 0x43, 0xb6, 0x75]] {
        let positions = finite
            .windows(4)
            .enumerate()
            .filter_map(|(i, b)| (b == id).then_some(i + 4))
            .collect::<Vec<_>>();
        for position in positions {
            let width = finite[position].leading_zeros() as usize + 1;
            live[position] = ((1u16 << (9 - width)) - 1) as u8;
            live[position + 1..position + width].fill(0xff);
        }
    }
    assert_eq!(decode_audio_bytes(&live).unwrap(), expected);
    assert!(decode_audio_bytes(&live[..live.len() - 1]).is_err());
}

#[test]
fn extreme_container_timestamps_return_error_without_panicking() {
    let mut data = document(2, 0, 312, false);
    let scale = data
        .windows(3)
        .position(|b| b == [0x2a, 0xd7, 0xb1])
        .unwrap()
        + 4;
    data[scale..scale + 8].copy_from_slice(&1_000_000_000_000_000_000u64.to_be_bytes());
    let stamps = data
        .windows(2)
        .enumerate()
        .filter_map(|(i, b)| (b == [0xe7, 0x88]).then_some(i + 2))
        .collect::<Vec<_>>();
    data[stamps[1]..stamps[1] + 8].copy_from_slice(&u64::MAX.to_be_bytes());
    assert!(decode_audio_bytes(&data).is_err());
}

#[test]
fn nonopus_matroska_with_late_tracks_uses_legacy_decoder() {
    let data = include_bytes!("../../../../tests/fixtures/unlace/nonopus-vorbis.mka");
    // Checksummed metadata is now supported. Late Tracks still require
    // the existing generic demux for non-Opus codecs.
    let late = include_bytes!("../../../../tests/fixtures/unlace/nonopus-late-tracks.mka");
    let mut demux = Demuxer::new(
        Cursor::new(late),
        AudioSelection::First,
        DemuxLimits::default(),
    )
    .unwrap();
    let mut refused = false;
    loop {
        match demux.poll() {
            Err(_) => {
                refused = true;
                break;
            }
            Ok(DemuxEvent::End(_)) => break,
            _ => {}
        }
    }
    assert!(refused, "fixture must exercise an admission difference");
    let pcm = decode_audio_bytes(data).unwrap();
    assert!(!pcm.is_empty());
    assert_eq!(decode_audio_bytes(late).unwrap(), pcm);
    let file = audio_file(".mka", data);
    assert_eq!(
        decode_audio_file(file.path().to_str().unwrap()).unwrap(),
        pcm
    );
}

#[test]
fn unidentified_codec_requires_positive_non_opus_selection() {
    use super::super::input::Input;
    let vorbis = include_bytes!("../../../../tests/fixtures/unlace/nonopus-vorbis.mka");
    let opus = include_bytes!("../../../../tests/fixtures/opus/opus_rate48.webm");
    for (data, should_allow) in [(vorbis.as_slice(), true), (opus.as_slice(), false)] {
        // Exhaust the test probe budget after the EBML signature, before
        // codec selection. The ordinary classifier still identifies both.
        let result = UnlaceSource::probe_with_budget(Cursor::new(data), None, 4);
        let error = result
            .err()
            .expect("bounded codec identification must fail");
        assert!(error.is::<CodecIdentificationError>());
        let format = Input::Bytes(Bytes::from_static(data))
            .probe_format(None)
            .unwrap();
        assert_eq!(
            require_non_opus_after_identification_error(&*format, Some(error)).is_ok(),
            should_allow
        );
        assert_eq!(
            require_non_opus_after_identification_error(&*format, None).is_ok(),
            should_allow
        );
    }
    let conflict = include_bytes!("../../../../tests/fixtures/opus/opus_sf16.webm");
    let error = UnlaceSource::probe(Cursor::new(conflict.as_slice()), None)
        .err()
        .unwrap();
    assert!(!error.is::<CodecIdentificationError>());
    assert!(format!("{error:#}").contains("InputRateMismatch"));
}

#[test]
fn probe_budget_caps_reads_across_seeks_and_handles_short_reads() {
    let enabled = Arc::new(AtomicBool::new(true));
    let mut input = ProbeInput {
        inner: Cursor::new(vec![7u8; 32]),
        remaining: 5,
        bounded: Arc::clone(&enabled),
    };
    let mut buf = [0u8; 16];
    assert_eq!(input.read(&mut buf).unwrap(), 5);
    input.seek(SeekFrom::Start(0)).unwrap();
    assert!(input.read(&mut buf).is_err());
    enabled.store(false, Ordering::Relaxed);
    assert_eq!(input.read(&mut buf).unwrap(), 16);
    struct ShortReads(Cursor<Vec<u8>>);
    impl Read for ShortReads {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = b.len().min(1);
            self.0.read(&mut b[..n])
        }
    }
    impl Seek for ShortReads {
        fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(p)
        }
    }
    let mut source = UnlaceSource::probe(ShortReads(Cursor::new(document(2, 0, 312, false))), None)
        .unwrap()
        .unwrap();
    assert_eq!(source.next_block(None).unwrap().unwrap().len(), 2880 - 312);
}

#[test]
fn unknown_codec_falls_back_before_pcm_but_invalid_opus_does_not() {
    let mut unknown = document(2, 0, 312, false);
    let index = unknown.windows(6).position(|p| p == b"A_OPUS").unwrap();
    unknown[index..index + 6].copy_from_slice(b"A_TEST");
    assert!(
        UnlaceSource::probe(Cursor::new(unknown), None)
            .unwrap()
            .is_none()
    );
    let mut gain = document(2, 0, 312, false);
    let head = gain.windows(8).position(|p| p == b"OpusHead").unwrap();
    gain[head + 16] = 1;
    assert!(UnlaceSource::probe(Cursor::new(gain), None).is_err());
}

#[test]
fn stereo_single_pass_matches_streamed_channels_in_order() {
    use super::super::opus::CHANNEL_DECODE_PASSES;
    let data = Bytes::from_static(include_bytes!(
        "../../../../tests/fixtures/unlace/late_stereo.webm"
    ));
    let before = CHANNEL_DECODE_PASSES.with(|count| count.get());
    let split = decode_audio_bytes_shared_channels(data.clone()).unwrap();
    assert_eq!(CHANNEL_DECODE_PASSES.with(|count| count.get()), before + 1);
    assert_eq!(split.len(), 2);
    assert_ne!(split[0], split[1]);
    for (channel, expected) in split.iter().enumerate() {
        let pcm = PcmSource::from_bytes(data.clone(), None, ChannelSelect::One(channel))
            .unwrap()
            .drain_to_vec(None)
            .unwrap();
        assert_eq!(&pcm, expected);
    }
    let file = audio_file(".webm", &data);
    assert_eq!(
        load_audio_channels(file.path().to_str().unwrap()).unwrap(),
        split
    );
    assert_eq!(CHANNEL_DECODE_PASSES.with(|count| count.get()), before + 2);
}

#[test]
fn multiple_tracks_and_selected_track_mismatch_are_errors() {
    for (second_default, reason) in [
        (false, "Multiple enabled WebM audio tracks"),
        (true, "WebM audio track selection mismatch"),
    ] {
        let input = document_with_tracks(2, 0, &opus_tracks(312, false, Some(second_default)));
        let result = UnlaceSource::probe(Cursor::new(input), None);
        assert!(
            result
                .err()
                .is_some_and(|e| format!("{e:#}").contains(reason)),
            "expected: {reason}"
        );
    }
}
