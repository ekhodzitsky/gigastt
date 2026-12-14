//! Each shard must prove both local native links, never another shard's output.
use super::*;

#[test]
fn test_shard_uses_both_native_receipts_from_its_own_output() {
    let dir = tempfile::tempdir().unwrap();
    let context = Context {
        root: dir.path().to_owned(),
        temp: dir.path().to_owned(),
        environment: Default::default(),
    };
    let library = Path::new("/native/libonnxruntime.a");
    let row = serde_json::json!({
        "reason":"build-script-executed", "package_id":PACKAGE,
        "linked_paths":["native=/native"], "linked_libs":["stdc++","static=onnxruntime"]
    })
    .to_string();
    let criterion = dir.path().join("target/criterion");
    let tokenizer = dir.path().join("target/tokenizer-paired");
    for path in [&criterion, &tokenizer] {
        fs::create_dir_all(path).unwrap();
        fs::write(path.join("base-build.jsonl"), &row).unwrap();
    }
    let verify = |role| verify_physical_links(&context, role, library);
    fs::write(criterion.join("candidate-build.jsonl"), &row).unwrap();
    for shard in [Role::Decode, Role::Mel, Role::Resample, Role::Transcript] {
        verify(shard).unwrap();
    }
    assert!(verify(Role::Tokenizer).is_err());
    assert!(verify(Role::Bench).is_err());
    fs::write(tokenizer.join("candidate-build.jsonl"), &row).unwrap();
    verify(Role::Tokenizer).unwrap();
    verify(Role::Bench).unwrap();
    fs::write(criterion.join("base-build.jsonl"), "").unwrap();
    assert!(verify(Role::Decode).is_err());
    assert!(verify(Role::Transcript).is_err());
    verify(Role::Tokenizer).unwrap();
}
