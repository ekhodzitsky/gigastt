//! Verify CLI fallback output and stale-record cleanup.

use std::{fs, process::Command};

#[test]
fn test_force_check_returns_false_and_removes_previous_receipt() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("output");
    let receipt = root.path().join("target/performance-identity/bench.json");
    fs::create_dir_all(receipt.parent().unwrap()).unwrap();
    fs::write(&receipt, "stale").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_performance-identity"))
        .args(["check", "bench", "--force", "true"])
        .current_dir(root.path())
        .env("GITHUB_OUTPUT", &output)
        .output()
        .unwrap();
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8(result.stdout).unwrap(),
        "Performance identity unavailable (explicit full or pilot run); physical result required.\n"
    );
    assert_eq!(fs::read_to_string(output).unwrap(), "reused=false\n");
    assert!(!receipt.exists());
}

#[test]
fn test_failed_record_removes_stale_receipt_without_reuse_output() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("output");
    let receipt = root.path().join("target/performance-identity/speaker.json");
    fs::create_dir_all(receipt.parent().unwrap()).unwrap();
    fs::write(&receipt, "stale").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_performance-identity"))
        .args(["record", "speaker"])
        .current_dir(root.path())
        .env_remove("GITHUB_SHA")
        .env("GITHUB_OUTPUT", &output)
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(!receipt.exists());
    assert!(!output.exists());
    assert!(
        String::from_utf8(result.stdout)
            .unwrap()
            .contains("physical result required.")
    );
}

#[test]
fn test_each_shard_has_an_independent_receipt_and_honors_force() {
    for role in ["decode", "mel", "resample", "tokenizer"] {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("output");
        let dir = root.path().join("target/performance-identity");
        fs::create_dir_all(&dir).unwrap();
        let receipt = dir.join(format!("{role}.json"));
        let aggregate = dir.join("bench.json");
        fs::write(&receipt, "stale").unwrap();
        fs::write(&aggregate, "other role").unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_performance-identity"))
            .args(["check", role, "--force", "true"])
            .current_dir(root.path())
            .env("GITHUB_OUTPUT", &output)
            .output()
            .unwrap();
        assert!(result.status.success(), "{role}");
        assert_eq!(fs::read_to_string(output).unwrap(), "reused=false\n");
        assert!(!receipt.exists());
        assert!(aggregate.is_file());
    }
}
