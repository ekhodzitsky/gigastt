//! Validate fixture seek/concat semantics without loading inference dependencies.
use gigastt_benchmark_tools::wav::{self, Format};
use std::{fs, path::Path};

fn fixture(path: &Path, rate: u32, samples: &[i16]) {
    let len = (samples.len() * 2) as u32;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((36 + len).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(rate.to_le_bytes());
    bytes.extend((rate * 2).to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(len.to_le_bytes());
    for sample in samples {
        bytes.extend(sample.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn test_exact_long_fixture_and_duration() {
    let temp = tempfile::tempdir().unwrap();
    let first = temp.path().join("first.wav");
    let second = temp.path().join("second.wav");
    let long = temp.path().join("out/long.wav");
    fixture(&first, 16000, &[1, -2, 3]);
    fixture(&second, 16000, &[4, -5]);
    let duration = wav::concatenate(&[first.clone(), second.clone()], &long, 2).unwrap();
    assert_eq!(duration, 10.0 / 16000.0);
    assert_eq!(wav::duration(&long).unwrap(), duration);
    let expected = temp.path().join("expected.wav");
    fixture(&expected, 16000, &[1, -2, 3, 4, -5, 1, -2, 3, 4, -5]);
    assert_eq!(fs::read(long).unwrap(), fs::read(expected).unwrap());
    assert_eq!(wav::duration(&first).unwrap(), 3.0 / 16000.0);
}

#[test]
fn test_chunk_padding_and_sample_rate_validation() {
    let temp = tempfile::tempdir().unwrap();
    let first = temp.path().join("first.wav");
    fixture(&first, 16000, &[1, 2]);
    let mut bytes = fs::read(&first).unwrap();
    let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    bytes[4..8].copy_from_slice(&(size + 10).to_le_bytes());
    bytes.splice(12..12, b"JUNK\x01\x00\x00\x00x\x00".iter().copied());
    fs::write(&first, bytes).unwrap();
    let actual = wav::read(&first).unwrap();
    assert_eq!(
        actual.format,
        Format {
            channels: 1,
            width: 2,
            rate: 16000
        }
    );
    assert_eq!(actual.data, [1, 0, 2, 0]);
    let second = temp.path().join("second.wav");
    fixture(&second, 8000, &[3]);
    assert!(wav::concatenate(&[first, second], &temp.path().join("out.wav"), 2).is_err());
}

#[test]
fn test_truncated_data_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("truncated.wav");
    fixture(&path, 16000, &[1, 2, 3]);
    let mut bytes = fs::read(&path).unwrap();
    bytes.pop();
    fs::write(&path, bytes).unwrap();
    assert!(wav::read(&path).is_err());
    assert!(wav::duration(&path).is_err());
}
