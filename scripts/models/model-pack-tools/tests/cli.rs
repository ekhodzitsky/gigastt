//! CLI checks must reject prohibited downloads before any side effect or network request.

use gigastt_model_pack_tools::download::require_https;
use std::process::Command;

#[test]
fn test_explicit_https_only() {
    for url in ["https://example.test/path", "HTTPS://example.test/path"] {
        assert!(require_https(url).is_ok());
    }
    for url in [
        "file:///tmp/data",
        "http://example.test/path",
        "https://user@example.test/path",
        "https:///absent",
        "https://example.test/abc#fragment",
    ] {
        assert!(require_https(url).is_err(), "{url}");
    }
}

#[test]
fn test_cli_offline_and_signature_options_reject_before_network() {
    let temp = tempfile::tempdir().unwrap();
    let destination = temp.path().join("never");
    let path = destination.to_str().unwrap();
    for (binary, global, flag) in [
        (env!("CARGO_BIN_EXE_package-v4-rnnt"), vec![], "--sha256"),
        (
            env!("CARGO_BIN_EXE_package-v4-profiles"),
            vec!["--bundle", "gigaam-v4-vad-fp32-cpu-v1"],
            "--index-sha256",
        ),
    ] {
        assert_rejected(binary, &global, flag, path);
        assert!(!destination.exists());
    }
}

fn assert_rejected(binary: &str, global: &[&str], flag: &str, path: &str) {
    let sha = "0".repeat(64);
    let args = [
        "download",
        "--url",
        "https://example.invalid/release",
        flag,
        &sha,
        "--destination",
        path,
    ];
    let result = Command::new(binary)
        .args(global)
        .arg("--offline")
        .args(args)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let result = Command::new(binary)
        .args(global)
        .args(args)
        .args(["--signature", "sig"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let result = Command::new(binary)
        .env("PATH", "")
        .args(global)
        .args(args)
        .args(["--signature", "sig", "--public-key", "key"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
}
