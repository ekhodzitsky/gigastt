//! Model-free screening inventory and protocol regressions.
use super::*;

#[test]
fn frozen_population_and_duplicate_native_rows_fail_closed() {
    let temp = tempfile::tempdir().unwrap();
    let (prepared, native) = input_paths(temp.path());
    fs::create_dir_all(prepared.parent().unwrap()).unwrap();
    fs::create_dir_all(native.parent().unwrap()).unwrap();
    let rows: Vec<_> = (0..COUNT).map(|i| json!({"id":i,"condition":"s8","variant":"decoded_float","path":"audio.wav","audio_sha256":"a".repeat(64)})).collect();
    let mut expected: Vec<_> = (0..COUNT)
        .map(|i| json!({"id":i,"condition":"s8","hypothesis":" example "}))
        .collect();
    fs::write(
        &prepared,
        serde_json::to_vec(&json!({"rows":rows})).unwrap(),
    )
    .unwrap();
    fs::write(
        &native,
        serde_json::to_vec(&json!({"rows":expected})).unwrap(),
    )
    .unwrap();
    assert_eq!(load_inputs(temp.path()).unwrap().samples.len(), COUNT);
    expected[1] = expected[0].clone();
    fs::write(
        &native,
        serde_json::to_vec(&json!({"rows":expected})).unwrap(),
    )
    .unwrap();
    assert!(load_inputs(temp.path()).is_err());
}

#[test]
fn matching_receipts_use_trimmed_hypothesis_bytes() {
    let sample = Sample {
        id: json!("fixture"),
        condition: "s8".into(),
        path: PathBuf::new(),
        audio_sha256: "abc".into(),
        expected: "hello".into(),
    };
    let value = receipt(&sample, " hello\n");
    assert_eq!(value["match"], true);
    assert_eq!(value["hypothesis_sha256"], hash_bytes(b"hello"));
    assert_eq!(value["expected_hypothesis_sha256"], hash_bytes(b"hello"));
    assert_eq!(receipt(&sample, "different")["match"], false);
}

#[test]
fn request_requires_exact_audio_hash() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("audio.wav");
    fs::write(&path, b"fixture").unwrap();
    let sample = Sample {
        id: json!(1),
        condition: "s8".into(),
        path,
        audio_sha256: "0".repeat(64),
        expected: "hello".into(),
    };
    let client = Client::builder().no_proxy().build().unwrap();
    assert!(
        request(&client, "http://127.0.0.1:1", &sample)
            .unwrap_err()
            .to_string()
            .contains("audio SHA-256")
    );
}
