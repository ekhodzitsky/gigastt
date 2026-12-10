//! Byte-preserving fixture patch regression tests.
use gigastt_benchmark_tools::opus_fixture::{
    ogg_crc, patch_ogg_input_rate, patch_webm_sampling_frequency, rewrite_live_clusters,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const CLUSTER: &[u8] = &[0x1f, 0x43, 0xb6, 0x75];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/gigastt-core/tests/fixtures/opus")
}

fn fixture(name: &str) -> Vec<u8> {
    fs::read(fixtures().join(name)).unwrap()
}

// Reconstruct the original known-size cluster shape from committed payloads.
// The output should then match the archived unknown-size fixture byte for byte.
fn known_clusters(live: &[u8]) -> Vec<u8> {
    let offsets: Vec<_> = live
        .windows(CLUSTER.len())
        .enumerate()
        .filter_map(|(offset, window)| (window == CLUSTER).then_some(offset))
        .collect();
    assert_eq!(offsets.len(), 4);
    let mut result = live[..offsets[0]].to_vec();
    for (index, &start) in offsets.iter().enumerate() {
        assert_eq!(live[start + 4], 0xff);
        let payload = start + 5;
        let end = offsets.get(index + 1).copied().unwrap_or(live.len());
        let length = u16::try_from(end - payload).unwrap();
        assert!(length < 0x3fff);
        result.extend_from_slice(CLUSTER);
        result.extend_from_slice(&(0x4000 | length).to_be_bytes());
        result.extend_from_slice(&live[payload..end]);
    }
    result
}

#[test]
fn test_live_cluster_rewrite_matches_archived_fixture() {
    let live = fixture("opus_tone_webm_live.webm");
    let known = known_clusters(&live);
    let (patched, count) = rewrite_live_clusters(&known).unwrap();
    assert_eq!(count, 4);
    assert_eq!(patched, live);
    // Already-unknown first cluster consumes the remaining stream, as before.
    let (unchanged, count) = rewrite_live_clusters(&live).unwrap();
    assert_eq!(count, 0);
    assert_eq!(unchanged, live);
}

#[test]
fn test_ogg_crc_and_capture_rate_match_archived_fixture() {
    let data = fixture("opus_rate48.ogg");
    let patched = patch_ogg_input_rate(&data).unwrap();
    assert_eq!(patched, fixture("opus_head16.ogg"));
    assert_eq!(ogg_crc(b"123456789"), 0x89a1897f);
    let segments = usize::from(patched[26]);
    let page_end = 27
        + segments
        + patched[27..27 + segments]
            .iter()
            .map(|&byte| usize::from(byte))
            .sum::<usize>();
    let crc = u32::from_le_bytes(patched[22..26].try_into().unwrap());
    let mut page = patched[..page_end].to_vec();
    page[22..26].fill(0);
    assert_eq!(ogg_crc(&page), crc);
    assert_eq!(patched[page_end..], data[page_end..]);
}

#[test]
fn test_sampling_frequency_matches_archived_fixture() {
    let source = fixture("opus_rate48.webm");
    assert_eq!(
        patch_webm_sampling_frequency(&source).unwrap(),
        fixture("opus_sf16.webm")
    );
}

#[test]
fn test_invalid_ebml_and_truncated_ogg_fail_closed() {
    for input in [
        b"".as_slice(),
        b"\0",
        b"\x1a\x45\xdf\xa3\xff",
        b"\x1a\x45\xdf\xa3\x80\x18\x53\x80\x67\x80",
    ] {
        assert!(rewrite_live_clusters(input).is_err());
    }
    let mut known = known_clusters(&fixture("opus_tone_webm_live.webm"));
    known.pop();
    assert!(rewrite_live_clusters(&known).is_err());
    assert!(patch_ogg_input_rate(b"OpusHead").is_err());
    let mut data = fixture("opus_rate48.ogg");
    data.pop();
    assert!(patch_ogg_input_rate(&data).is_err());
    let mut corrupt = fixture("opus_rate48.ogg");
    corrupt[22] ^= 1;
    assert!(patch_ogg_input_rate(&corrupt).is_err());
}

#[test]
fn test_missing_or_duplicate_sampling_frequency_rejected() {
    let mut marker = vec![0xb5, 0x88];
    marker.extend_from_slice(&48000.0f64.to_be_bytes());
    assert!(patch_webm_sampling_frequency(b"no frequency").is_err());
    assert!(patch_webm_sampling_frequency(&[marker.clone(), marker].concat()).is_err());
}

#[test]
fn test_cli_rate_tags_writes_exact_files() {
    let temp = tempfile::tempdir().unwrap();
    let root = fixtures();
    let ogg = temp.path().join("head16.ogg");
    let webm = temp.path().join("sf16.webm");
    let output = Command::new(env!("CARGO_BIN_EXE_patch-opus-fixture"))
        .arg("rate-tags")
        .arg(root.join("opus_rate48.ogg"))
        .arg(&ogg)
        .arg(root.join("opus_rate48.webm"))
        .arg(&webm)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(fs::read(ogg).unwrap(), fixture("opus_head16.ogg"));
    assert_eq!(fs::read(webm).unwrap(), fixture("opus_sf16.webm"));
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "patched OpusHead input rate and WebM SamplingFrequency to 16 kHz\n"
    );
}
