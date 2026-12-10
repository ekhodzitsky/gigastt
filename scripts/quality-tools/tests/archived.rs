//! Recompute the exact committed scores and model-transition evidence.
use gigastt_quality_tools::{
    LONG_MANIFEST, RELEASE, alignment, digest, prepare::Manifest, quality, read_json, short,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn repository() -> PathBuf {
    if let Some(root) = std::env::var_os("GIGASTT_QUALITY_TEST_ROOT") {
        return PathBuf::from(root);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn test_committed_short_form_evidence_and_approval_sha256() {
    let root = repository();
    let release: Value = read_json(&root.join(RELEASE)).unwrap();
    let report: Value =
        read_json(&root.join(release["short_form_evidence"].as_str().unwrap())).unwrap();
    assert!(short::check_repository(&root).unwrap().is_empty());
    for (head, approval) in release["short_form_transition"].as_object().unwrap() {
        assert_eq!(
            short::evidence_digest(&report, head).unwrap(),
            approval["evidence_sha256"].as_str().unwrap()
        );
    }
}

#[test]
fn test_all_archived_long_form_scores_and_gates() {
    let root = repository();
    let release: Value = read_json(&root.join(RELEASE)).unwrap();
    let manifest: Manifest = read_json(&root.join(LONG_MANIFEST)).unwrap();
    for head in ["rnnt", "e2e_rnnt"] {
        let directory = root
            .join("benchmark/results/rnnt-quantization/2026-10-09")
            .join(head);
        let report: Value = read_json(&directory.join("report.json")).unwrap();
        let failures = quality::compare(&report, &release).unwrap();
        assert_eq!(
            serde_json::to_value(failures).unwrap(),
            report["failures"],
            "{head}"
        );
        for case in report["cases"].as_array().unwrap() {
            let sample = manifest
                .samples
                .iter()
                .find(|s| case["id"] == s.id)
                .unwrap();
            for arm in ["baseline", "candidate"] {
                for measurement in case[arm].as_array().unwrap() {
                    check_score(&directory, measurement, &sample.reference);
                }
            }
        }
    }
}

fn check_score(directory: &Path, measurement: &Value, reference: &str) {
    let sha = measurement["transcript_sha256"].as_str().unwrap();
    let path = directory.join("transcripts").join(format!("{sha}.json"));
    assert_eq!(digest(&path).unwrap(), sha);
    let transcript: Value = read_json(&path).unwrap();
    let score = alignment::score(reference, transcript["text"].as_str().unwrap()).unwrap();
    let value = serde_json::to_value(score).unwrap();
    for key in [
        "reference_words",
        "edits",
        "deletion_runs",
        "words_in_deletion_runs",
    ] {
        assert_eq!(value[key], measurement[key], "{sha} {key}");
    }
}
