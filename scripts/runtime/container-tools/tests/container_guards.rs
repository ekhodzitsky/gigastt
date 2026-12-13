//! Port of the model-free shell qualification controls; no Docker or network required.
use std::{path::PathBuf, process::Command};

fn root() -> PathBuf {
    std::env::var_os("GIGASTT_CONTAINER_TEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.."))
}

fn shell(function: &str, args: &[&str]) -> bool {
    let result = Command::new("bash")
        .args([
            "-c",
            r#"source scripts/runtime/check-v4-container-ctc.sh; "$@""#,
            "sh",
            function,
        ])
        .args(args)
        .current_dir(root())
        .output()
        .unwrap();
    result.status.success()
}

#[test]
fn test_memory_threshold() {
    let total = (15 * 1024u64.pow(2)).to_string();
    let required = (7 * 1024u64.pow(2)).to_string();
    assert!(shell("require_memory", &[&total, &required]));
    assert!(!shell(
        "require_memory",
        &[&total, &(7 * 1024u64.pow(2) - 1).to_string()]
    ));
    assert!(!shell(
        "require_memory",
        &[&(15 * 1024u64.pow(2) - 1).to_string(), &required]
    ));
    assert!(!shell("require_memory", &["", "invalid"]));
    assert!(!shell(
        "require_memory",
        &[&total, &(15 * 1024u64.pow(2) + 1).to_string()]
    ));
}

#[test]
fn test_invalid_mode_exits_before_docker() {
    for args in [&["supplemental"][..], &["--ctc-only", "--ctc-only"][..]] {
        let result = Command::new("bash")
            .arg("scripts/runtime/check-v4-container.sh")
            .args(args)
            .current_dir(root())
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(2));
    }
}

const WRONG_FAMILY: &str = r#"Error: invalid Multilingual-v2 streaming manifest

Caused by:
    TOML parse error at line 36, column 12
       |
    36 | [artifacts.e2e_ctc]
       |            ^^^^^^^
    unknown variant `e2e_ctc`, expected one of `frontend`, `step`, `raw_decoder`, `raw_joint`, `raw_tokenizer`, `e2e_decoder`, `e2e_joint`, `e2e_tokenizer`, `official_state_manifest`, `official_manifest_alias`, `official_saved_config`
"#;
const MISSING: &str = r#"Error: model load error at /models/file

Caused by:
    0: missing versioned model pack manifest
    1: No such file or directory (os error 2)
"#;
const MISMATCH: &str = r#"Error: model load error at /models/file

Caused by:
    0: invalid v4 CTC streaming manifest
    1: TOML parse error at line 32, column 12
       32 | [artifacts.config]
       unknown variant `config`, expected one of `frontend`, `step`, `raw_ctc`, `e2e_ctc`
"#;

fn require_rejection(label: &str, rc: &str, output: &str) -> bool {
    shell("require_ctc_rejection", &[label, rc, output])
}

fn check_exit_codes(label: &str, diagnostic: &str) {
    assert!(require_rejection(label, "1", diagnostic));
    for rc in ["0", "124", "125"] {
        assert!(!require_rejection(label, rc, diagnostic));
    }
}

#[test]
fn test_ctc_wrong_family_rejection() {
    let label = "ctc-as-multilingual";
    check_exit_codes(label, WRONG_FAMILY);
    assert!(!require_rejection(label, "1", "Error: model load error"));
    assert!(!require_rejection(
        label,
        "1",
        "Error: invalid Multilingual-v2 streaming manifest"
    ));
    for altered in [
        WRONG_FAMILY.replace("[artifacts.e2e_ctc]", "[artifacts.unknown]"),
        WRONG_FAMILY.replace("unknown variant `e2e_ctc`", "unknown variant `unknown`"),
        WRONG_FAMILY.replace("Multilingual-v2", "v4 CTC"),
    ] {
        assert!(!require_rejection(label, "1", &altered));
    }
}

fn check_pack_diagnostic(label: &str, diagnostic: &str) {
    check_exit_codes(label, diagnostic);
    assert!(!require_rejection(
        label,
        "1",
        "Error: model load error at /models/file"
    ));
    assert!(!require_rejection(
        label,
        "1",
        &diagnostic.replace("/models/file", "/other")
    ));
}

#[test]
fn test_missing_pack_negative_diagnostic() {
    check_pack_diagnostic("missing-pack", MISSING);
    assert!(!require_rejection(
        "missing-pack",
        "1",
        &MISSING.replace("os error 2", "os error 13")
    ));
}

#[test]
fn test_mismatched_native_negative_diagnostic() {
    check_pack_diagnostic("mismatched-native", MISMATCH);
    assert!(!require_rejection(
        "mismatched-native",
        "1",
        &MISMATCH.replace("[artifacts.config]", "[artifacts.other]")
    ));
    assert!(!require_rejection(
        "mismatched-native",
        "1",
        &MISMATCH.replace("unknown variant", "other diagnostic")
    ));
}

#[test]
fn test_memory_events_fail_closed() {
    let good = "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0";
    assert!(shell("require_memory_events", &["1", "2", good]));
    for peak in ["0", "3", "max"] {
        assert!(!shell("require_memory_events", &[peak, "2", good]));
    }
    for events in [
        String::new(),
        good.replace("oom 0", "oom 1"),
        good.replace("oom_kill 0", "oom_kill 1"),
        format!("{good}\noom_kill 1"),
    ] {
        assert!(!shell("require_memory_events", &["1", "2", &events]));
    }
}
