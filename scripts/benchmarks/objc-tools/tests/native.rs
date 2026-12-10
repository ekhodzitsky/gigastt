//! Native record and peak RSS receipt parsing remains strict.
use gigastt_objc_tools::native::{peak_rss, record, verify_sha};
use gigastt_revision_tools::sha;
use std::fs;

#[test]
fn test_one_exact_peak_rss_record_required() {
    assert_eq!(
        peak_rss("other\n  1234 maximum resident set size\nmore").unwrap(),
        1234
    );
    for log in [
        "missing",
        "bad maximum resident set size",
        "1 maximum resident set size\n2 maximum resident set size",
    ] {
        assert!(peak_rss(log).is_err());
    }
}

#[test]
fn test_single_native_probe_json_object_required() {
    let correct = "objc revision {\"fixtures\":[1,2,3]}";
    assert_eq!(record(correct, "objc revision ").unwrap()["fixtures"][0], 1);
    assert!(record("missing", "objc revision ").is_err());
    assert!(record(&format!("{correct}\n{correct}"), "objc revision ").is_err());
    assert!(record("objc revision {invalid}", "objc revision ").is_err());
    assert!(record(correct, "objc cached load ").is_err());
}

#[test]
fn test_probe_copy_hash_detects_mutation() {
    let temp = tempfile::tempdir().unwrap();
    let binary = temp.path().join("probe");
    fs::write(&binary, b"native probe").unwrap();
    let expected = sha(&binary).unwrap();
    verify_sha(&binary, &expected).unwrap();
    fs::write(&binary, b"changed probe").unwrap();
    assert!(verify_sha(&binary, &expected).is_err());
}
