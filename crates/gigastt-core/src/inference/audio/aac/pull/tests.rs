use super::*;
use crate::inference::audio::aac::{
    self,
    support::{self, Block},
};
use bytes::Bytes;
use std::io::{Read, Seek, SeekFrom, Write};

fn fixture(rate: u32, channels: usize, he: bool) -> Vec<u8> {
    let n = rate as usize * 2 + 13;
    let planes: Vec<Vec<f32>> = (0..channels)
        .map(|ch| {
            (0..n)
                .map(|i| 0.2 * (i as f32 * (0.07 + ch as f32 * 0.03)).sin())
                .collect()
        })
        .collect();
    syom::encode_with(
        &planes,
        rate,
        &syom::EncodeOptions::m4a()
            .with_pns(true)
            .with_he(he)
            .with_bitrate_bps(48_000.min(rate * channels as u32 * 4)),
    )
    .unwrap()
}

fn collect(next: impl FnMut() -> Result<Option<AacBlock>>) -> Vec<Block> {
    let (blocks, error) = support::collect(next);
    assert_eq!(error, None);
    blocks
}

fn worker_output(bytes: &[u8]) -> Vec<Block> {
    let mut worker = aac::spawn_worker(
        Reader::bytes(Bytes::copy_from_slice(bytes)),
        ChannelSelect::Mono,
        None,
    )
    .unwrap();
    collect(|| worker.recv())
}

fn temp_file(bytes: &[u8]) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    file
}

fn compare(bytes: Vec<u8>) {
    let expected = worker_output(&bytes);
    let mut input = Reader::bytes(Bytes::from(bytes.clone()));
    let mut pull = try_open(&mut input, ChannelSelect::Mono, None)
        .unwrap()
        .unwrap();
    assert_eq!(collect(|| pull.recv()), expected);
    let file = temp_file(&bytes);
    let mut input = Reader::File(std::fs::File::open(file.path()).unwrap());
    let mut pull = try_open(&mut input, ChannelSelect::Mono, None)
        .unwrap()
        .unwrap();
    assert_eq!(collect(|| pull.recv()), expected);
}

#[test]
fn test_aac_m4a_pull_preserves_worker_batches_and_native_bits() {
    for rate in [8_000, 22_050, 48_000] {
        for channels in [1, 2] {
            compare(fixture(rate, channels, false));
        }
    }
    compare(fixture(48_000, 2, true));
    let mut partial = fixture(48_000, 2, false);
    let at = partial.windows(4).position(|w| w == b"elst").unwrap();
    let skip = u32::from_be_bytes(partial[at + 16..at + 20].try_into().unwrap());
    let play = u32::from_be_bytes(partial[at + 12..at + 16].try_into().unwrap());
    partial[at + 16..at + 20].copy_from_slice(&(skip + 17).to_be_bytes());
    partial[at + 12..at + 16].copy_from_slice(&(play - 17).to_be_bytes());
    compare(partial);
}

#[test]
fn test_aac_transport_classification_preserves_public_raw_id3_file_bytes_batches() {
    let pcm: Vec<_> = (0..96_013).map(|i| (i as f32 * 0.03).sin() * 0.1).collect();
    let tagged = syom::encode(&[&pcm], 48_000).unwrap();
    let at = if tagged.starts_with(b"ID3") {
        10 + tagged[6..10]
            .iter()
            .fold(0usize, |n, b| (n << 7) | usize::from(*b))
    } else {
        0
    };
    for bytes in [tagged[at..].to_vec(), tagged] {
        let expected = worker_output(&bytes);
        let file = temp_file(&bytes);
        let sources = [
            aac::try_open_bytes(Bytes::from(bytes), ChannelSelect::Mono, None)
                .unwrap()
                .unwrap(),
            aac::try_open_path(file.path().to_str().unwrap(), ChannelSelect::Mono, None)
                .unwrap()
                .unwrap(),
        ];
        for mut source in sources {
            let actual = collect(|| source.recv_block(None));
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn test_aac_transport_classification_keeps_non_aac_mp4_fallthrough() {
    let mut bytes = fixture(48_000, 1, false);
    let at = bytes.windows(4).position(|w| w == b"mp4a").unwrap();
    bytes[at..at + 4].copy_from_slice(b"avc1");
    let file = temp_file(&bytes);
    assert!(
        aac::try_open_bytes(Bytes::from(bytes), ChannelSelect::Mono, None)
            .unwrap()
            .is_none()
    );
    assert!(
        aac::try_open_path(file.path().to_str().unwrap(), ChannelSelect::Mono, None)
            .unwrap()
            .is_none()
    );
}

fn check_duration_limit(bytes: &[u8]) {
    // Opening only prepares the bounded source. The public windowed
    // consumer enforces the source-frame budget before publishing output.
    let file = temp_file(bytes);
    for result in [
        crate::inference::audio::decode_audio_bytes_shared_bounded(
            Bytes::copy_from_slice(bytes),
            Some(0.1),
        ),
        crate::inference::audio::decode::decode_audio_file_bounded(
            file.path().to_str().unwrap(),
            Some(0.1),
        ),
    ] {
        let error = result.expect_err("a 100 ms budget cannot return two seconds of PCM");
        assert!(
            matches!(error.downcast_ref::<crate::error::GigasttError>(),
                Some(crate::error::GigasttError::AudioTooLong { observed_secs, limit_secs })
                    if *observed_secs > *limit_secs && *limit_secs <= 0.1),
            "{error:#}"
        );
    }
}
#[test]
fn test_aac_m4a_pull_refuses_real_completion_errors_and_budget_excess() {
    let mut bytes = fixture(48_000, 1, false);
    check_duration_limit(&bytes);
    let at = bytes.windows(4).position(|w| w == b"elst").unwrap();
    bytes[at + 12..at + 16].copy_from_slice(&480_000u32.to_be_bytes());
    let mut reader = Reader::bytes(Bytes::from(bytes));
    let mut pull = try_open(&mut reader, ChannelSelect::Mono, None)
        .unwrap()
        .unwrap();
    let mut got_error = false;
    for _ in 0..32 {
        match pull.recv() {
            Err(_) => {
                got_error = true;
                break;
            }
            Ok(None) => break,
            Ok(Some(_)) => {}
        }
    }
    assert!(
        got_error,
        "intentional batch pauses must not swallow real EOF failures"
    );
    assert!(
        pull.recv().unwrap().is_none(),
        "real errors terminate the source"
    );
}

#[test]
fn test_aac_m4a_pull_fallback_rewinds_shared_file_cursor() {
    let bytes = fixture(48_000, 1, false);
    let mut reader = Reader::bytes(Bytes::from(bytes.clone()));
    let mut clone = reader.clone_for_pull().unwrap();
    clone.seek(SeekFrom::End(0)).unwrap();
    reader.force_rewind().unwrap();
    let mut head = [0; 8];
    reader.read_exact(&mut head).unwrap();
    assert_eq!(head, bytes[..8]);
    let file = temp_file(&bytes);
    let mut reader = Reader::File(std::fs::File::open(file.path()).unwrap());
    let mut clone = reader.clone_for_pull().unwrap();
    clone.seek(SeekFrom::End(0)).unwrap();
    reader.force_rewind().unwrap();
    reader.read_exact(&mut head).unwrap();
    assert_eq!(head, bytes[..8]);
}

#[test]
fn test_aac_m4a_pull_restores_on_small_stack_without_worker() {
    let bytes = fixture(48_000, 2, false);
    let stack = if cfg!(debug_assertions) {
        512 * 1024
    } else {
        128 * 1024
    };
    std::thread::Builder::new()
        .stack_size(stack)
        .spawn(move || {
            let mut reader = Reader::bytes(Bytes::from(bytes));
            let mut pull = try_open(&mut reader, ChannelSelect::Mono, None)
                .unwrap()
                .unwrap();
            let count: usize = collect(|| pull.recv()).into_iter().map(|row| row.0).sum();
            assert_eq!(count, 96_013);
        })
        .unwrap()
        .join()
        .unwrap();
}
