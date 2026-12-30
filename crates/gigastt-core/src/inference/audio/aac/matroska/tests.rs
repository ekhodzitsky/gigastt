use super::*;

const CRC: &[u8] = include_bytes!("../../../../../tests/fixtures/aac/speech.mka");
const STRICT: &[u8] = include_bytes!("../../../../../tests/fixtures/aac/speech-unlace.mka");

fn open(data: &[u8]) -> MatroskaSource {
    MatroskaSource::open(Reader::bytes(bytes::Bytes::copy_from_slice(data)), None)
        .unwrap()
        .unwrap()
}

#[test]
fn test_matroska_aac_demux_selection_and_native_count() {
    let mut strict = open(STRICT);
    let mut checked = open(CRC);
    for source in [&mut strict, &mut checked] {
        let (mut blocks, mut frames) = (0, 0);
        while let Some(block) = source.next_block(None).unwrap() {
            assert_eq!(block.rate, 48000);
            assert_eq!(block.planes.len(), 1);
            assert_eq!(block.len(), 1024);
            blocks += 1;
            frames += block.len();
        }
        assert_eq!((blocks, frames), (189, 193536));
    }
}

#[test]
fn test_matroska_aac_corrupt_header_crc_is_not_retried() {
    for offset in [57, 218, 296] {
        let mut bytes = CRC.to_vec();
        assert_eq!(&bytes[offset..offset + 2], &[0xbf, 0x84]);
        bytes[offset + 2] ^= 1;
        let error = MatroskaSource::open(Reader::bytes(bytes::Bytes::from(bytes)), None)
            .err()
            .expect("invalid header CRC must fail before PCM");
        assert!(format!("{error:#}").contains("CRC"), "{error:#}");
    }
}

#[test]
fn test_matroska_aac_late_crc_is_not_retried() {
    for offset in [382, 632, 33924] {
        let mut bytes = CRC.to_vec();
        assert_eq!(&bytes[offset..offset + 2], &[0xbf, 0x84]);
        bytes[offset + 2] ^= 1;
        let mut source = open(&bytes);
        let mut count = 0;
        loop {
            match source.next_block(None) {
                Ok(Some(block)) => count += block.len(),
                Ok(None) => panic!("corrupt late CRC must not reach completion"),
                Err(error) => {
                    assert!(format!("{error:#}").contains("CRC"), "{error:#}");
                    break;
                }
            }
        }
        assert!(count <= 193536);
    }
}

fn element(id: u32, bytes: &[u8]) -> Vec<u8> {
    let ib = id.to_be_bytes();
    let start = ib.iter().position(|b| *b != 0).unwrap();
    let mut out = ib[start..].to_vec();
    let width = (1..=8)
        .find(|n| bytes.len() < ((1usize << (7 * n)) - 1))
        .unwrap();
    let size = (bytes.len() as u64 | (1u64 << (7 * width))).to_be_bytes();
    out.extend_from_slice(&size[8 - width..]);
    out.extend_from_slice(bytes);
    out
}

fn num(id: u32, value: u64) -> Vec<u8> {
    element(id, &value.to_be_bytes())
}

// Test-only independent bitwise IEEE CRC recipe for stored master payload.
fn checked_master(id: u32, bytes: &[u8]) -> Vec<u8> {
    let mut crc = 0xffff_ffffu32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
        }
    }
    let mut payload = element(0xbf, &(!crc).to_le_bytes());
    payload.extend_from_slice(bytes);
    element(id, &payload)
}

fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = unlace::demux::Demuxer::new(
        std::io::Cursor::new(data),
        unlace::demux::AudioSelection::First,
        Default::default(),
    )
    .unwrap();
    let mut aus = Vec::new();
    while aus.len() < 2 {
        if let unlace::demux::DemuxEvent::Packet(packet) = reader.poll().unwrap() {
            aus.push(packet.data.to_vec());
        }
    }
    aus
}

fn track(codec: &[u8], private: Option<&[u8]>) -> Vec<u8> {
    let mut track = num(0xd7, 1);
    track.extend(num(0x73c5, 1));
    track.extend(num(0x83, 2));
    track.extend(element(0x86, codec));
    if let Some(private) = private {
        track.extend(element(0x63a2, private));
    }
    track
}

fn add_audio(track: &mut Vec<u8>, rate: f64, channels: u64) {
    let mut audio = element(0xb5, &rate.to_be_bytes());
    audio.extend(num(0x9f, channels));
    track.extend(element(0xe1, &audio));
}

fn fixture(track: &[u8], cluster: &[u8], legacy: bool) -> Vec<u8> {
    let mut info = num(0x2ad7b1, 1_000_000);
    info.extend(element(0x4d80, b"gigastt tests"));
    let title: &[u8] = if legacy {
        b"synthetic legacy LC fixture"
    } else {
        b"synthetic fixture"
    };
    info.extend(element(0x5741, title));
    let master = if legacy { checked_master } else { element };
    let mut segment = master(0x1549a966, &info);
    segment.extend(master(0x1654ae6b, &element(0xae, track)));
    segment.extend(master(0x1f43b675, cluster));
    let mut ebml = element(0x4282, b"matroska");
    ebml.extend(num(0x4287, 4));
    ebml.extend(num(0x4285, 2));
    let mut file = element(0x1a45dfa3, &ebml);
    file.extend(element(0x18538067, &segment));
    file
}

#[test]
fn test_legacy_matroska_aac_lc_without_asc() {
    use crate::inference::audio::decode_audio_bytes;
    let aus = access_units(CRC);
    let mut cluster = num(0xe7, 0);
    for (timestamp, au) in [0i16, 21].into_iter().zip(&aus) {
        let mut block = vec![0x81];
        block.extend(timestamp.to_be_bytes());
        block.push(0x80);
        block.extend_from_slice(au);
        cluster.extend(element(0xa3, &block));
    }

    let make = |codec: &[u8], private: Option<&[u8]>, rate: f64, channels: u64| {
        let mut track = track(codec, private);
        add_audio(&mut track, rate, channels);
        fixture(&track, &cluster, true)
    };
    // LC, 48 kHz, one channel, 1024-sample frame.
    let modern = make(b"A_AAC", Some(&[0x11, 0x88]), 48000., 1);
    let expected = decode_audio_bytes(&modern).unwrap();
    assert_eq!(expected.len(), 682);
    for codec in [b"A_AAC/MPEG2/LC", b"A_AAC/MPEG4/LC"] {
        let legacy = make(codec, None, 48000., 1);
        let mut source = open(&legacy);
        assert_eq!(source.next_block(None).unwrap().unwrap().len(), 1024);
        assert_eq!(source.next_block(None).unwrap().unwrap().len(), 1024);
        assert!(source.next_block(None).unwrap().is_none());
        assert_eq!(decode_audio_bytes(&legacy).unwrap(), expected);
    }
    for (codec, rate, channels) in [
        (b"A_AAC".as_slice(), 48000., 1),
        (b"A_AAC/MPEG4/MAIN", 48000., 1),
        (b"A_AAC/MPEG4/LC/SBR", 48000., 1),
        (b"A_AAC/MPEG4/LC", 48100., 1),
        (b"A_AAC/MPEG4/LC", 48000., 3),
    ] {
        assert!(decode_audio_bytes(&make(codec, None, rate, channels)).is_err());
    }
}

fn laced_fixture(aus: &[Vec<u8>], pad: i64) -> Vec<u8> {
    let mut track = track(b"A_AAC", Some(&[0x11, 0x88, 0x56, 0xe5, 0x00]));
    track.extend(num(0x56aa, 1_000_000)); // 48 priming samples
    add_audio(&mut track, 48000., 1);
    let mut block = vec![0x81, 0, 0, 2, 1]; // Xiph lacing, 2 AUs
    let len = aus[0].len();
    block.extend(std::iter::repeat_n(255, len / 255));
    block.push((len % 255) as u8);
    block.extend_from_slice(&aus[0]);
    block.extend_from_slice(&aus[1]);
    let mut group = element(0xa1, &block);
    group.extend(element(0x75a2, &pad.to_be_bytes()));
    let mut cluster = num(0xe7, 0);
    cluster.extend(element(0xa0, &group));
    fixture(&track, &cluster, false)
}

#[test]
fn test_matroska_aac_laced_block_padding_and_delay() {
    // Extract two real AUs and establish a native PCM reference before
    // embedding them in a new Xiph-laced BlockGroup.
    let mut reference = open(STRICT);
    let mut expected = Vec::new();
    for _ in 0..2 {
        expected.extend(
            reference
                .next_block(None)
                .unwrap()
                .unwrap()
                .planes
                .remove(0),
        );
    }

    let aus = access_units(STRICT);
    for pad in [-1_000_000i64, 1_000_000, 0, 41_666_667] {
        let mut source = open(&laced_fixture(&aus, pad));
        let block = source.next_block(None).unwrap().unwrap();
        let start = 48 + if pad < 0 { 48 } else { 0 };
        let end = expected.len()
            - if pad > 0 {
                ns_to_samples(pad as u64, 48000).unwrap()
            } else {
                0
            };
        assert_eq!(block.planes[0], expected[start..end]);
        if pad == 41_666_667 {
            assert_eq!(block.len(), 0);
            assert_eq!(source.raw_frames, 2048);
            assert!(source.next_block(Some(&|| true)).is_err());
        }
        assert!(source.next_block(None).unwrap().is_none());
    }
}

#[test]
fn test_matroska_aac_native_trim_integral_and_once() {
    let mut block = NativeBlock {
        rate: 48000,
        planes: vec![vec![0., 1., 2., 3., 4.], vec![5., 6., 7., 8., 9.]],
    };
    let one = ns_to_samples(20833, 48000).unwrap();
    assert_eq!(one, 1);
    assert!(ns_to_samples(10000, 48000).is_err());
    block.trim(one, one).unwrap();
    assert_eq!(block.planes, vec![vec![1., 2., 3.], vec![6., 7., 8.]]);
    assert!(block.trim(2, 2).is_err());
}
