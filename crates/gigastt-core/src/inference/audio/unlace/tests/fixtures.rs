use crate::inference::audio::tests::ebml::{element, num};

pub(super) fn document(blocks: usize, padding: i64, skip: u16, stereo: bool) -> Vec<u8> {
    document_with_tracks(blocks, padding, &opus_tracks(skip, stereo, None))
}

pub(super) fn opus_tracks(skip: u16, stereo: bool, second_default: Option<bool>) -> Vec<u8> {
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, if stereo { 2 } else { 1 }]);
    head.extend_from_slice(&skip.to_le_bytes());
    head.extend_from_slice(&48000u32.to_le_bytes());
    head.extend_from_slice(&[0, 0, 0]);
    let make_track = |number: u64, default: bool| {
        let mut track = num(0xd7, number);
        track.extend(num(0x73c5, number));
        track.extend(num(0x88, u64::from(default)));
        track.extend(num(0x83, 2));
        track.extend(element(0x86, b"A_OPUS"));
        track.extend(element(0x63a2, &head));
        track.extend(num(0x56aa, u64::from(skip) * 1_000_000_000 / 48000));
        track.extend(num(0x56bb, 80_000_000));
        let mut audio = element(0xb5, &48000f64.to_be_bytes());
        audio.extend(num(0x9f, if stereo { 2 } else { 1 }));
        track.extend(element(0xe1, &audio));
        element(0xae, &track)
    };
    let mut tracks = make_track(1, !second_default.unwrap_or(false));
    if let Some(default) = second_default {
        tracks.extend(make_track(2, default));
    }
    tracks
}

pub(super) fn document_with_tracks(blocks: usize, padding: i64, tracks: &[u8]) -> Vec<u8> {
    let mut info = num(0x2ad7b1, 1_000_000);
    info.extend(element(0x4d80, b"gigastt tests"));
    info.extend(element(0x5741, b"synthetic fixture"));
    let mut segment = element(0x1549a966, &info);
    segment.extend(element(0x1654ae6b, tracks));
    for index in 0..blocks {
        let mut cluster = num(0xe7, (index * 60) as u64);
        let mut block = vec![0x81, 0, 0, 4, 2]; // fixed lacing, three 20ms silence packets
        block.extend_from_slice(&[0xf8, 0xff, 0xfe, 0xf8, 0xff, 0xfe, 0xf8, 0xff, 0xfe]);
        let mut group = element(0xa1, &block);
        group.extend(num(0x9b, 60));
        group.extend(element(0x75a2, &padding.to_be_bytes()));
        cluster.extend(element(0xa0, &group));
        segment.extend(element(0x1f43b675, &cluster));
    }
    let mut ebml = element(0x4282, b"webm");
    ebml.extend(num(0x4287, 4));
    ebml.extend(num(0x4285, 2));
    let mut out = element(0x1a45dfa3, &ebml);
    out.extend(element(0x18538067, &segment));
    out
}
