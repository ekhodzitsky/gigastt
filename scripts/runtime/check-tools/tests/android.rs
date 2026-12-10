//! Offline compatibility tests requiring no SDK or Maven downloads.

use gigastt_check_tools::{android, file_digest, read_json, repository_root};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::TempDir;
use zip::{ZipWriter, write::SimpleFileOptions};

struct Fixture {
    _temp: TempDir,
    archive: PathBuf,
    metadata: Value,
    pin: Value,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let archive = temp.path().join("runtime.aar");
        Self {
            _temp: temp,
            archive,
            metadata: json!({
                "packages": [{"id": "ort-sys-id", "name": "ort-sys"}],
                "resolve": {"nodes": [{"id": "ort-sys-id", "features": ["api-26", "api-27"]}]}
            }),
            pin: json!({"version":"1.27.0", "sha256": "0".repeat(64)}),
        }
    }

    fn make_archive(&mut self, api: u32, missing: Option<&str>, elf: &[u8]) {
        let mut archive = ZipWriter::new(File::create(&self.archive).unwrap());
        let options = SimpleFileOptions::default();
        archive
            .start_file("headers/onnxruntime_c_api.h", options)
            .unwrap();
        archive
            .write_all(format!("#define ORT_API_VERSION {api}\n").as_bytes())
            .unwrap();
        for abi in ["arm64-v8a", "armeabi-v7a", "x86_64"] {
            if missing != Some(abi) {
                archive
                    .start_file(format!("jni/{abi}/libonnxruntime.so"), options)
                    .unwrap();
                archive.write_all(elf).unwrap();
            }
        }
        archive.finish().unwrap();
        self.pin["sha256"] = json!(file_digest(&self.archive).unwrap());
    }

    fn check(&self, aar: Option<&Path>) -> anyhow::Result<u32> {
        android::check(&self.metadata, &self.pin, aar)
    }

    fn expect_error(&self, aar: Option<&Path>, text: &str) {
        let error = self.check(aar).unwrap_err();
        assert!(format!("{error:#}").contains(text), "{error:#}");
    }
}

#[test]
fn test_matching_api_and_all_abis_pass() {
    let mut f = Fixture::new();
    f.make_archive(27, None, b"\x7fELFfixture");
    assert_eq!(f.check(Some(&f.archive)).unwrap(), 27);
}

#[test]
fn test_drift_and_new_dependency_api_fail() {
    let mut f = Fixture::new();
    f.pin["version"] = json!("1.24.2");
    f.expect_error(None, "API 27");
    f.metadata["resolve"]["nodes"][0]["features"] = json!(["api-28"]);
    f.expect_error(None, "API 28");
}

#[test]
fn test_old_rust_api_can_use_newer_runtime() {
    let mut f = Fixture::new();
    f.metadata["resolve"]["nodes"][0]["features"] = json!(["api-24"]);
    assert_eq!(f.check(None).unwrap(), 24);
    f.metadata["resolve"]["nodes"][0]["features"] = json!(["unknown"]);
    assert_eq!(f.check(None).unwrap(), 17);
}

#[test]
fn test_checksum_header_abi_and_elf_mismatches_fail() {
    let mut f = Fixture::new();
    f.make_archive(27, None, b"\x7fELFfixture");
    f.pin["sha256"] = json!("0".repeat(64));
    f.expect_error(Some(&f.archive), "checksum");
    f.make_archive(24, None, b"\x7fELFfixture");
    f.expect_error(Some(&f.archive), "header");
    f.make_archive(27, Some("armeabi-v7a"), b"\x7fELFfixture");
    f.expect_error(Some(&f.archive), "armeabi-v7a");
    f.make_archive(27, None, b"not ELF");
    f.expect_error(Some(&f.archive), "not ELF");
}

#[test]
fn test_missing_or_ambiguous_dependency_fails_closed() {
    let mut f = Fixture::new();
    f.metadata["packages"] = json!([]);
    f.expect_error(None, "one ort-sys");
    f.metadata["packages"] = json!([{"id":"one","name":"ort-sys"},{"id":"two","name":"ort-sys"}]);
    f.expect_error(None, "one ort-sys");
}

#[test]
fn test_invalid_pin_is_rejected_even_without_archive() {
    let mut f = Fixture::new();
    f.pin["sha256"] = json!("A".repeat(64));
    f.expect_error(None, "invalid Android runtime");
    f.pin["sha256"] = json!("0".repeat(64));
    f.pin["version"] = json!("1.27");
    f.expect_error(None, "invalid Android runtime");
}

#[test]
fn test_repository_pin_supports_current_api_31() {
    let mut f = Fixture::new();
    f.pin = read_json(&repository_root().join("packaging/android/onnxruntime.json")).unwrap();
    f.metadata["resolve"]["nodes"][0]["features"] = json!(["api-31"]);
    assert_eq!(f.check(None).unwrap(), 31);
}

#[test]
fn test_api_31_requires_matching_header_and_rejects_27() {
    let mut f = Fixture::new();
    f.metadata["resolve"]["nodes"][0]["features"] = json!(["api-31"]);
    f.expect_error(None, "API 31");
    f.pin["version"] = json!("1.31.0");
    f.make_archive(31, None, b"\x7fELFfixture");
    assert_eq!(f.check(Some(&f.archive)).unwrap(), 31);
    f.make_archive(27, None, b"\x7fELFfixture");
    f.expect_error(Some(&f.archive), "header");
}

#[test]
fn test_workflow_checks_archive_before_build_with_trusted_tools() {
    let root = repository_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/android-aar.yml")).unwrap();
    assert!(workflow.contains("ref: ${{ github.workflow_sha }}"));
    assert!(workflow.contains("path: .workflow-tools"));
    let command =
        ".workflow-tools/scripts/runtime/check-tools/Cargo.toml --bin check-android-runtime";
    assert!(workflow.find(command).unwrap() < workflow.find("- name: Build native libs").unwrap());
    assert!(workflow.contains("--aar ort-android.aar"));
    let ci = std::fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap();
    assert!(ci.contains("scripts/runtime/check-tools/Cargo.toml --bin check-android-runtime"));
}
