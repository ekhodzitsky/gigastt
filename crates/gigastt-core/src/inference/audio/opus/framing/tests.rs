use super::*;

fn split_opus_packet(packet: &[u8]) -> Result<opura::Packet<'_>> {
    parse(packet, |_| Ok(()))
}

/// TOC config 31 (CELT fullband, 20 ms frames) with the requested frame
/// code — the configuration Chromium's `MediaRecorder` emits.
fn celt_toc(code: u8) -> u8 {
    (31 << 3) | code
}

fn split(packet: &[u8]) -> Result<Vec<Vec<u8>>> {
    let framing = split_opus_packet(packet)?;
    Ok(framing.frames().iter().map(|f| f.to_vec()).collect())
}

#[test]
fn test_samples_per_frame_covers_the_toc_table() {
    let expected = [
        480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 480, 960, 120,
        240, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960,
    ];
    for (config, samples) in expected.into_iter().enumerate() {
        let packet = [(config as u8) << 3];
        assert_eq!(split_opus_packet(&packet).unwrap().frame_samples(), samples);
    }
}

#[test]
fn test_split_code0_is_one_frame() {
    let packet = [celt_toc(0), 1, 2, 3];
    let framing = split_opus_packet(&packet).expect("code 0");
    assert_eq!(framing.frames(), [&[1u8, 2, 3][..]]);
    assert_eq!(framing.duration_samples(), 960);
}

#[test]
fn test_split_code1_halves_the_payload() {
    assert_eq!(
        split(&[celt_toc(1), 1, 2, 3, 4]).expect("code 1"),
        vec![vec![1, 2], vec![3, 4]]
    );
    // 120 ms cap: two 20 ms frames is fine, and the duration doubles.
    let packet = [celt_toc(1), 1, 2];
    let framing = split_opus_packet(&packet).expect("code 1");
    assert_eq!(framing.duration_samples(), 1920);
}

#[test]
fn test_split_code1_odd_payload_is_rejected() {
    assert!(split_opus_packet(&[celt_toc(1), 1, 2, 3]).is_err());
}

#[test]
fn test_split_code2_reads_a_one_byte_length() {
    assert_eq!(
        split(&[celt_toc(2), 2, 1, 2, 3, 4]).expect("code 2"),
        vec![vec![1, 2], vec![3, 4]]
    );
}

#[test]
fn test_split_code2_reads_a_two_byte_length() {
    // RFC 6716 §3.2.1: a first byte of 252 or more means a second byte
    // follows and the length is `second * 4 + first`. The original decoder instead
    // treated bit 7 as a continuation flag, so it mis-sliced here and at
    // every explicit length of 128 bytes or more.
    let first_len = 253 + 4; // 253 + 1 * 4, encoded as [253, 1]
    let mut packet = vec![celt_toc(2), 253, 1];
    packet.extend(std::iter::repeat_n(0xAA, first_len));
    packet.extend([1, 2, 3]);
    let frames = split(&packet).expect("code 2 with a long first frame");
    assert_eq!(frames[0].len(), first_len);
    assert_eq!(frames[1], vec![1, 2, 3]);
}

#[test]
fn test_split_code2_length_overrunning_the_packet_is_rejected() {
    assert!(split_opus_packet(&[celt_toc(2), 9, 1, 2]).is_err());
}

#[test]
fn test_split_code3_cbr_divides_the_payload_evenly() {
    // The shape Chromium emits: three 20 ms frames, CBR, no padding.
    let mut packet = vec![celt_toc(3), 3];
    packet.extend([1, 2, 3, 4, 5, 6]);
    assert_eq!(
        split(&packet).expect("code 3 CBR"),
        vec![vec![1, 2], vec![3, 4], vec![5, 6]]
    );
}

#[test]
fn test_split_code3_cbr_uneven_payload_is_rejected() {
    let mut packet = vec![celt_toc(3), 3];
    packet.extend([1, 2, 3, 4, 5]);
    assert!(split_opus_packet(&packet).is_err());
}

#[test]
fn test_split_code3_vbr_reads_lengths_for_all_but_the_last_frame() {
    // VBR flag set: the first two frames carry explicit lengths, the last
    // takes the remainder.
    let mut packet = vec![celt_toc(3), 0x80 | 3, 1, 2];
    packet.extend([1, 2, 2, 3, 4, 5]);
    assert_eq!(
        split(&packet).expect("code 3 VBR"),
        vec![vec![1], vec![2, 2], vec![3, 4, 5]]
    );
}

#[test]
fn test_split_code3_cbr_strips_padding() {
    // Padding flag set, one padding byte declaring two bytes of padding.
    let mut packet = vec![celt_toc(3), 0x40 | 2, 2];
    packet.extend([1, 2, 3, 4]);
    packet.extend([0, 0]);
    assert_eq!(
        split(&packet).expect("code 3 CBR with padding"),
        vec![vec![1, 2], vec![3, 4]]
    );
}

#[test]
fn test_split_code3_padding_count_of_255_continues() {
    // A padding byte of 255 contributes 254 and reads another byte.
    let mut packet = vec![celt_toc(3), 0x40 | 1, 255, 1];
    packet.extend([7, 7, 7]);
    packet.extend(std::iter::repeat_n(0, 255));
    assert_eq!(
        split(&packet).expect("code 3 with a long padding run"),
        vec![vec![7, 7, 7]]
    );
}

#[test]
fn test_split_code3_vbr_strips_padding() {
    let mut packet = vec![celt_toc(3), 0xC0 | 2, 2, 1];
    packet.extend([9, 8, 7]);
    packet.extend([0, 0]);
    assert_eq!(
        split(&packet).expect("code 3 VBR with padding"),
        vec![vec![9], vec![8, 7]]
    );
}

#[test]
fn test_split_code3_zero_frame_count_is_rejected() {
    assert!(split_opus_packet(&[celt_toc(3), 0]).is_err());
}

#[test]
fn test_split_code3_over_120ms_is_rejected() {
    // Seven 20 ms frames is 140 ms, past the RFC 6716 packet maximum.
    let mut packet = vec![celt_toc(3), 7];
    packet.extend(std::iter::repeat_n(1, 7));
    assert!(split_opus_packet(&packet).is_err());
}

#[test]
fn test_split_code3_truncated_headers_are_rejected() {
    // Frame count byte missing, padding count missing, and VBR lengths
    // that run past the end.
    assert!(split_opus_packet(&[celt_toc(3)]).is_err());
    assert!(split_opus_packet(&[celt_toc(3), 0x40 | 1]).is_err());
    assert!(split_opus_packet(&[celt_toc(3), 0x80 | 3, 200, 200, 1]).is_err());
}

#[test]
fn test_split_empty_packet_is_rejected() {
    assert!(split_opus_packet(&[]).is_err());
}

#[test]
fn test_frame_size_limit_and_error_match_the_single_frame_decoder() {
    let mut packet = vec![celt_toc(0); 1 + 1275];
    assert_eq!(split_opus_packet(&packet).unwrap().frames()[0].len(), 1275);
    packet.push(0);
    let error = split_opus_packet(&packet).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Opus decode error: Opus framing: Opus frame exceeds 1275 bytes"
    );
}

#[test]
fn test_invalid_headers_preserve_diagnostics_before_duration_errors() {
    let toc = celt_toc(3);
    let cases: &[(&[u8], &str)] = &[
        (&[], "Opus packet is empty"),
        (&[celt_toc(2), 252], "Opus packet: truncated frame length"),
        (
            &[celt_toc(2), 9],
            "Opus packet: code 2 first frame overruns packet",
        ),
        (&[toc, 0x41, 255], "Opus packet: truncated padding count"),
        (&[toc, 0x41, 3], "Opus packet: padding overruns packet"),
        (
            &[toc, 0x41, 1],
            "Opus packet: padding overlaps the frame data",
        ),
        (&[toc, 7], "Opus packet: 6720 samples exceeds 120 ms"),
        (
            &[toc, 7, 0],
            "Opus packet: code 3 CBR payload of 1 does not divide into 7 frames",
        ),
        (&[toc, 0x87, 1], "Opus packet: truncated frame length"),
        (
            &[toc, 0x82, 3],
            "Opus packet: code 3 frame lengths overrun packet",
        ),
    ];
    for (packet, expected) in cases {
        assert_eq!(
            split_opus_packet(packet).unwrap_err().to_string(),
            *expected
        );
    }
}

#[test]
fn test_oversized_vbr_tail_preserves_earlier_decode_failure() {
    use super::super::{ChannelSelect, OpusStream};
    let decode_error = |packet: &[u8]| {
        let mut stream = OpusStream::new(2, ChannelSelect::Mono).unwrap();
        let mut pcm = vec![1.0];
        let error = stream.decode_packet(packet, &mut pcm).unwrap_err();
        assert_eq!(pcm, [1.0]);
        error.to_string()
    };
    let mut first = vec![255; 1276];
    first[0] = 12;
    let expected = decode_error(&first);
    assert!(expected.contains("Opus SILK"));
    for mut packet in [vec![14, 255, 255], vec![15, 0xc2, 2, 255, 255]] {
        packet.extend_from_slice(&first[1..]);
        packet.extend([0; 1278]);
        assert_eq!(decode_error(&packet), expected);
    }
}
