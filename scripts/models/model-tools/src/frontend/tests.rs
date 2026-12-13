//! Preserve little-endian tensor bits and reject changed destinations.
use super::*;
use std::io::Cursor;

fn sample() -> Vec<u8> {
    let window_bytes = WINDOW * 4;
    let filter_bytes = FREQUENCIES * MEL_BINS * 4;
    let metadata = serde_json::json!({
        format!("{PREFIX}spectrogram.window"): {"dtype":"F32","shape":[WINDOW],"data_offsets":[0,window_bytes]},
        format!("{PREFIX}mel_scale.fb"): {"dtype":"F32","shape":[FREQUENCIES,MEL_BINS],"data_offsets":[window_bytes,window_bytes+filter_bytes]}
    });
    let json = serde_json::to_vec(&metadata).unwrap();
    let mut contents = (json.len() as u64).to_le_bytes().to_vec();
    contents.extend(json);
    contents.extend(vec![0; window_bytes]);
    for i in 0..(FREQUENCIES * MEL_BINS) {
        contents.extend((i as u32).to_le_bytes());
    }
    contents
}

#[test]
fn transpose_only_axes_and_keep_exact_bytes() {
    let actual = reconstruct(&mut Cursor::new(sample())).unwrap();
    assert_eq!(actual.len(), (WINDOW + FREQUENCIES * MEL_BINS) * 4);
    assert_eq!(&actual[..WINDOW * 4], vec![0; WINDOW * 4]);
    for mel in [0, MEL_BINS - 1] {
        for freq in [0, FREQUENCIES - 1] {
            let i = (WINDOW + mel * FREQUENCIES + freq) * 4;
            assert_eq!(
                &actual[i..i + 4],
                ((freq * MEL_BINS + mel) as u32).to_le_bytes()
            );
        }
    }
}

#[test]
fn changed_or_truncated_inputs_cannot_publish() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("frontend.bin");
    write_exact(&path, b"exact").unwrap();
    write_exact(&path, b"exact").unwrap();
    assert!(write_exact(&path, b"other").is_err());
    assert_eq!(fs::read(&path).unwrap(), b"exact");
    let mut broken = sample();
    broken.truncate(broken.len() - 1);
    assert!(reconstruct(&mut Cursor::new(broken)).is_err());
    assert!(extract(&path, &tmp.path().join("new")).is_err());
}

#[test]
fn reconstructs_bundled_frontend_bits_from_frequency_major_layout() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let asset = fs::read(
        root.join("crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.f32le"),
    )
    .unwrap();
    let mut encoded = sample();
    let window_bytes = WINDOW * 4;
    let data_start = encoded.len() - asset.len();
    encoded[data_start..data_start + window_bytes].copy_from_slice(&asset[..window_bytes]);
    for frequency in 0..FREQUENCIES {
        for mel in 0..MEL_BINS {
            let source = (WINDOW + mel * FREQUENCIES + frequency) * 4;
            let target = data_start + (WINDOW + frequency * MEL_BINS + mel) * 4;
            encoded[target..target + 4].copy_from_slice(&asset[source..source + 4]);
        }
    }
    assert_eq!(reconstruct(&mut Cursor::new(encoded)).unwrap(), asset);
}
