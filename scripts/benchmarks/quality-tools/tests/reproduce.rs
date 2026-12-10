use gigastt_quality_tools::{
    digest_bytes,
    stitch::{Reproduction, prepare_reproduction},
    wav::{self, Layout},
};
use serde_json::Value;

#[test]
fn test_seam_reproduction_matches_original_wave_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("fixture.wav");
    let layout = Layout {
        rate: 16000,
        channels: 2,
    };
    let data: Vec<u8> = (0..64).collect();
    wav::write(&path, &data, layout).unwrap();
    let fixture: Value = serde_json::from_str(include_str!("reproduction.json")).unwrap();
    let case: Reproduction = serde_json::from_value(fixture["case"].clone()).unwrap();
    let prepared = prepare_reproduction(&case, temp.path()).unwrap();
    for (key, bytes) in prepared {
        assert_eq!(
            digest_bytes(&bytes),
            fixture["hashes"][key].as_str().unwrap()
        );
    }
    std::fs::write(path, b"bad").unwrap();
    assert!(prepare_reproduction(&case, temp.path()).is_err());
}

#[test]
fn test_invalid_riff_length_does_not_accept_audio_outside_container() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("fixture.wav");
    let mut encoded = wav::encode(&[0, 0], Layout::default()).unwrap();
    encoded[4..8].copy_from_slice(&4u32.to_le_bytes());
    std::fs::write(&path, &encoded).unwrap();
    assert!(wav::Wav::read(&path).is_err());
}
