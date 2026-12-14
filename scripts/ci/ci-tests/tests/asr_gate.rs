//! Exercise the hosted ASR barrier with complete, stale and mixed build records.
use gigastt_ci_tests::support::{has_all, workflow};
use std::fs;

#[test]
fn test_both_heads_must_pass_before_model_smoke() {
    let ci = workflow("ci");
    let worker = ci
        .split_once("  asr-performance:\n")
        .unwrap()
        .1
        .split_once("  asr-gate:\n")
        .unwrap()
        .0;
    has_all(
        worker,
        &[
            "fail-fast: false",
            "head: rnnt",
            "head: e2e_rnnt",
            "--head \"$ASR_HEAD\"",
            "Retain verified ASR head",
            "if-no-files-found: error",
        ],
    );
    has_all(
        &ci,
        &[
            "needs: [comparison-base, asr-performance]",
            "needs.asr-performance.result",
            "ASR_RESULT: ${{ needs.asr-gate.result }}",
            "Verify both ASR heads",
        ],
    );
}

fn verify_heads(root: &std::path::Path) -> bool {
    let ci = workflow("ci");
    let gate = ci
        .split_once("  asr-gate:\n")
        .unwrap()
        .1
        .split_once("  recognition-smoke:")
        .unwrap()
        .0;
    let script = gate.rsplit_once("run: |").unwrap().1;
    std::process::Command::new("bash")
        .args(["-c", script])
        .env("RUNNER_TEMP", root)
        .env("GITHUB_RUN_ID", "45")
        .env("GITHUB_RUN_ATTEMPT", "2")
        .env("BASE_SHA", "base")
        .env("GITHUB_SHA", "candidate")
        .output()
        .unwrap()
        .status
        .success()
}

#[test]
fn test_asr_barrier_rejects_missing_stale_and_mixed_heads() {
    let temp = tempfile::tempdir().unwrap();
    let reports = temp.path().join("verified-asr");
    let run = || verify_heads(temp.path());
    for head in ["rnnt", "e2e_rnnt"] {
        assert!(!run());
        let folder = reports.join(format!("verified-asr-45-2-{head}"));
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("verified"),
            format!("{head}\nbase\ncandidate\n45\n2\n"),
        )
        .unwrap();
        fs::write(folder.join("compiler"), "rustc 1.100.1\n").unwrap();
    }
    assert!(run());
    let other = reports.join("verified-asr-45-2-e2e_rnnt");
    fs::write(other.join("compiler"), "rustc 1.99.0\n").unwrap();
    assert!(!run());
    fs::write(other.join("compiler"), "rustc 1.100.1\n").unwrap();
    fs::write(other.join("verified"), "e2e_rnnt\nbase\ncandidate\n45\n1\n").unwrap();
    assert!(!run());
    fs::write(other.join("verified"), "rnnt\nbase\ncandidate\n45\n2\n").unwrap();
    assert!(!run());
}
