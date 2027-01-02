#![allow(clippy::unwrap_used, clippy::expect_used, reason = "Test data")]
mod fixtures;

use super::*;
use crate::{
    error::GigasttError,
    inference::audio::{decode, decode_audio_bytes_shared_bounded},
};
use bytes::Bytes;
use fixtures::{Chunked, boundaries, crc_frame, fixture, four_blocks, header_size};
use std::io::{Cursor, Error, Write};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use super::super::append_plane;
use super::super::support::{Outcome, block, collect, error_tag};

fn old(bytes: Vec<u8>) -> Outcome {
    let mut worker = super::super::spawn_worker(
        super::super::input::Reader::bytes(Bytes::from(bytes)),
        ChannelSelect::Mono,
        None,
    )
    .unwrap();
    collect(|| worker.recv())
}
fn pull<R: Read>(reader: R) -> (Outcome, AdtsPull<R>) {
    let mut source = AdtsPull::new(reader, ChannelSelect::Mono, None);
    source.forwarded = Some(Vec::new());
    let result = collect(|| source.recv());
    assert!(source.recv().unwrap().is_none());
    assert!(source.stash.len() <= STASH_BYTES);
    (result, source)
}

#[test]
fn test_aac_bare_adts_pull_native_batches_bits_file_bytes_profiles() {
    let cases = [
        (8_000, 1, 0),
        (8_000, 2, 0),
        (22_050, 1, 0),
        (22_050, 2, 0),
        (48_000, 1, 0),
        (48_000, 2, 0),
        (48_000, 2, 1),
        (48_000, 2, 2),
    ];
    for (rate, channels, profile) in cases {
        let bytes = fixture(rate, channels, profile);
        let expected = old(bytes.clone());
        assert!(expected.1.is_none(), "{expected:?}");
        assert_eq!((expected.0[0].1, expected.0[0].2), (rate, channels));
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let (actual, memory) = pull(Cursor::new(bytes.clone()));
        assert_eq!(actual, expected);
        assert_eq!(memory.forwarded.unwrap(), bytes);
        let (actual, disk) = pull(std::fs::File::open(file.path()).unwrap());
        assert_eq!(actual, expected);
        assert_eq!(disk.forwarded.unwrap(), bytes);
    }
}

// The old raw worker's actual feed_read/finish driver, with its same full-block
// emission and incomplete-tail-on-error discard; faults need a generic reader.
fn reference<R: Read>(mut reader: R) -> Outcome {
    let mut decoder = Decoder::new(stream_options(None));
    let mut batch: Option<AacBlock> = None;
    let mut blocks = Vec::new();
    let mut emit = |frame: Frame<'_>| {
        let b = batch.get_or_insert_with(|| AacBlock {
            frames: 0,
            samples: Vec::new(),
            rate: frame.sample_rate,
            channels: frame.planar.len(),
        });
        b.frames += frame.samples;
        append_plane(&mut b.samples, &frame, ChannelSelect::Mono);
        if b.frames >= BATCH_FRAMES {
            blocks.push(block(batch.take().unwrap()));
        }
        Ok(())
    };
    let result = decoder
        .feed_read(&mut reader, &mut emit)
        .and_then(|_| decoder.finish(&mut emit).map(|_| ()));
    match result {
        Ok(()) => {
            if let Some(b) = batch {
                blocks.push(block(b));
            }
            (blocks, None)
        }
        Err(error) => (blocks, Some(error_tag(map_aac(error)))),
    }
}

#[test]
fn test_aac_bare_adts_pull_forwards_junk_and_split_headers_exactly_once() {
    let raw = fixture(48_000, 1, 0);
    let edges = boundaries(&raw);
    let mut bytes = Vec::new();
    let mut seed = 145u32;
    for (i, pair) in edges[..9].windows(2).enumerate() {
        bytes.extend_from_slice(&raw[pair[0]..pair[1]]);
        for _ in 0..i + 1 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bytes.push((seed >> 24) as u8 & 0x7f);
        }
    }
    bytes.extend_from_slice(&raw[edges[8]..]);
    for chunk in [1, 2, 5, 6, 7, 13, 4096] {
        let expected = reference(Chunked::new(bytes.clone(), chunk, false));
        assert!(
            expected.1.is_none(),
            "valid resync fixture must decode: {expected:?}"
        );
        let (actual, source) = pull(Chunked::new(bytes.clone(), chunk, false));
        assert_eq!(actual, expected, "chunk={chunk}");
        let forwarded = source.forwarded.unwrap();
        assert_eq!(forwarded, bytes[..forwarded.len()]);
        if actual.1.is_none() {
            assert_eq!(forwarded, bytes);
        }
    }
}

#[test]
fn test_aac_bare_adts_pull_partial_crc_multirdb_and_completed_before_error() {
    let raw = fixture(48_000, 1, 0);
    let edges = boundaries(&raw);
    for n in [1, 5, 6, 7, raw.len() - 1] {
        let bytes = raw[..n].to_vec();
        assert_eq!(pull(Cursor::new(bytes.clone())).0, old(bytes));
    }
    let protected = crc_frame(&raw);
    let expected = old(protected.clone());
    assert!(expected.1.is_none(), "{expected:?}");
    assert_eq!(pull(Cursor::new(protected.clone())).0, expected);
    let mut corrupt = protected;
    corrupt[8] ^= 1;
    assert_eq!(pull(Cursor::new(corrupt.clone())).0, old(corrupt));
    for (bytes, frames) in [
        (raw.clone(), 4096),
        (fixture(48_000, 2, 1), 8192),
        (fixture(48_000, 2, 2), 8192),
    ] {
        let multi = four_blocks(&bytes);
        let expected = old(multi.clone());
        assert!(expected.1.is_none(), "{expected:?}");
        assert_eq!(expected.0[0].0, frames);
        assert_eq!(pull(Cursor::new(multi)).0, expected);
    }
    let mut broken = raw[..edges[24]].to_vec();
    let mut header = raw[..8].to_vec();
    header[2] = (header[2] & 0xc3) | (13 << 2);
    header_size(&mut header, 8191);
    broken.extend(header);
    let expected = old(broken.clone());
    assert_eq!(expected.0.len(), 1);
    assert!(expected.1.is_some());
    assert_eq!(pull(Cursor::new(broken)).0, expected);
}

#[test]
fn test_aac_bare_adts_pull_preserves_header_io_precedence_and_interrupted_reads() {
    let raw = fixture(48_000, 1, 0);
    let edges = boundaries(&raw);
    for mutation in 0..7 {
        let mut header = raw[..8].to_vec();
        header_size(&mut header, 8191);
        match mutation {
            0 | 1 => header[2] = (header[2] & 0xc3) | ((13 + mutation as u8) << 2),
            2 | 3 => {
                header[1] &= !1;
                header_size(&mut header, 7 + mutation - 2);
            }
            4 => header[1] |= 2,
            5 => header[2] = (header[2] & 0xc3) | (15 << 2),
            _ => header_size(&mut header, 6),
        }
        for padding in [0, 1, 4, 5, 6, 7] {
            let mut bytes = raw[..edges[1]].to_vec();
            bytes.extend(vec![0; padding]);
            bytes.extend_from_slice(&header);
            for chunk in [7, 13, 4096] {
                let expected = reference(Chunked::new(bytes.clone(), chunk, true));
                assert_eq!(
                    pull(Chunked::new(bytes.clone(), chunk, true)).0,
                    expected,
                    "mutation={mutation}padding={padding}chunk={chunk}"
                );
            }
        }
    }
    let mut reader = Chunked::new(raw.clone(), 17, false);
    reader.interrupt = true;
    assert_eq!(pull(reader).0, old(raw.clone()));
    let bytes = raw[..edges[25] - 1].to_vec();
    let expected = reference(Chunked::new(bytes.clone(), 4096, true));
    assert_eq!(expected.0.len(), 1);
    assert!(expected.1.is_some());
    assert_eq!(pull(Chunked::new(bytes, 4096, true)).0, expected);
}

#[test]
fn test_aac_bare_adts_pull_public_budget_and_cancel() {
    let raw = fixture(48_000, 1, 0);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&raw).unwrap();
    let path = file.path().to_str().unwrap();
    let bytes = Bytes::from(raw);
    for result in [
        decode_audio_bytes_shared_bounded(bytes.clone(), Some(0.1)),
        decode::decode_audio_file_bounded(path, Some(0.1)),
    ] {
        assert!(matches!(
            result.unwrap_err().downcast_ref::<GigasttError>(),
            Some(GigasttError::AudioTooLong { .. })
        ));
    }
    let calls = AtomicUsize::new(0);
    let abort = || calls.fetch_add(1, Ordering::Relaxed) >= 3;
    let memory = decode::decode_audio_bytes_with_abort(bytes, None, Some(&abort));
    calls.store(0, Ordering::Relaxed);
    let disk = decode::decode_audio_file_with_abort(path, None, Some(&abort));
    for result in [memory, disk] {
        assert!(matches!(
            result.unwrap_err().downcast_ref::<GigasttError>(),
            Some(GigasttError::Cancelled)
        ));
    }
}

#[test]
fn test_aac_bare_adts_pull_send_and_drop() {
    fn is_send<T: Send>() {}
    is_send::<super::super::Producer>();
    let reader = Chunked::new(fixture(48_000, 1, 0), 4096, false);
    let dropped = reader.dropped.clone();
    let reads = reader.reads.clone();
    let mut source = AdtsPull::new(reader, ChannelSelect::Mono, None);
    assert!(source.recv().unwrap().is_some());
    let before = reads.load(Ordering::Relaxed);
    drop(source);
    assert!(dropped.load(Ordering::Relaxed));
    assert_eq!(reads.load(Ordering::Relaxed), before);
}

#[test]
fn test_aac_bare_adts_pull_he_ps_small_stack() {
    for profile in [0, 1, 2] {
        let raw = fixture(48_000, if profile == 0 { 1 } else { 2 }, profile);
        let check = raw.clone();
        let stack = if cfg!(debug_assertions) {
            512 * 1024
        } else {
            128 * 1024
        };
        let actual = std::thread::Builder::new()
            .stack_size(stack)
            .spawn(move || pull(Cursor::new(raw)).0)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(actual, old(check));
    }
}

#[test]
fn test_aac_bare_adts_pull_groups_complete_aus_without_prefetch() {
    let raw = fixture(48_000, 1, 0);
    let edges = boundaries(&raw);
    let expected = old(raw.clone());
    let reader = Chunked::new(raw.clone(), READ_BYTES, false);
    let reads = reader.reads.clone();
    let mut source = AdtsPull::new(reader, ChannelSelect::Mono, None);
    source.forwarded = Some(Vec::new());
    let mut actual = Vec::new();
    let mut completed_frames = 0;
    while let Some(value) = source.recv().unwrap() {
        completed_frames += value.frames;
        if value.frames == BATCH_FRAMES {
            assert_eq!(completed_frames % 1024, 0);
            let end = edges[completed_frames / 1024];
            assert_eq!(source.forwarded.as_ref().unwrap().len(), end);
            // The read quantum remains fixed; no read beyond the ready AU.
            assert_eq!(reads.load(Ordering::Relaxed), end.div_ceil(READ_BYTES));
        }
        actual.push(block(value));
    }
    assert_eq!((actual, None), expected);
    assert_eq!(source.forwarded.as_ref().unwrap(), &raw);
    // Less than one feed per AU, even accounting for AUs crossing reads.
    assert!(source.feed_calls < edges.len() - 1);
}

#[test]
fn test_aac_bare_adts_pull_grouping_keeps_ready_boundary_for_four_rdb() {
    for profile in [0, 1, 2] {
        let raw = fixture(48_000, if profile == 0 { 1 } else { 2 }, profile);
        let multi = four_blocks(&raw);
        let many = multi.repeat(10);
        let reader = Chunked::new(many.clone(), READ_BYTES, false);
        let reads = reader.reads.clone();
        let dropped = reader.dropped.clone();
        let mut source = AdtsPull::new(reader, ChannelSelect::Mono, None);
        source.forwarded = Some(Vec::new());
        let first = source.recv().unwrap().unwrap();
        assert_eq!(first.frames, BATCH_FRAMES);
        let per_au = if profile == 0 { 4096 } else { 8192 };
        let boundary = multi.len() * (BATCH_FRAMES / per_au);
        assert_eq!(source.forwarded.as_ref().unwrap().len(), boundary);
        assert_eq!(reads.load(Ordering::Relaxed), boundary.div_ceil(READ_BYTES));
        // An early consumer stop may drop the source here, not decode the next AU.
        let at_stop = reads.load(Ordering::Relaxed);
        drop(source);
        assert!(dropped.load(Ordering::Relaxed));
        assert_eq!(reads.load(Ordering::Relaxed), at_stop);
        assert_eq!(pull(Cursor::new(many.clone())).0, old(many));
    }
}

#[test]
fn test_aac_bare_adts_pull_grouping_interior_crc_short_reads_and_public_errors() {
    let raw = fixture(48_000, 1, 0);
    let edges = boundaries(&raw);
    let valid = crc_frame(&raw);
    let mut corrupt = valid.clone();
    corrupt[8] ^= 1;
    for crc in [valid, corrupt] {
        let mut bytes = raw[..edges[2]].to_vec();
        bytes.extend_from_slice(&crc);
        bytes.extend_from_slice(&raw[edges[2]..]);
        for chunk in [7, 13, READ_BYTES] {
            let expected = reference(Chunked::new(bytes.clone(), chunk, false));
            assert_eq!(pull(Chunked::new(bytes.clone(), chunk, false)).0, expected);
        }
        let expected = old(bytes.clone());
        if let Some(expected_error) = expected.1 {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            file.write_all(&bytes).unwrap();
            for result in [
                crate::inference::audio::decode_audio_file(file.path().to_str().unwrap()),
                crate::inference::audio::decode_audio_bytes_shared(Bytes::from(bytes)),
            ] {
                assert_eq!(error_tag(result.unwrap_err()), expected_error);
            }
        }
    }
}
