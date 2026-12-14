//! Identity conditionals must never suppress coverage or unrelated CI jobs.

use gigastt_identity_tools::WORKFLOW;
use regex::Regex;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[test]
fn test_identity_conditionals_confined_to_performance_jobs() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let workflow = fs::read_to_string(root.join(WORKFLOW)).unwrap();
    let pattern = Regex::new(r"(?m)^  ([a-z0-9-]+):\n").unwrap();
    let matches: Vec<_> = pattern.captures_iter(&workflow).collect();
    let mut sections = BTreeMap::new();
    for (index, found) in matches.iter().enumerate() {
        let begin = found.get(0).unwrap().end();
        let end = matches
            .get(index + 1)
            .map(|next| next.get(0).unwrap().start())
            .unwrap_or(workflow.len());
        sections.insert(found.get(1).unwrap().as_str(), &workflow[begin..end]);
    }
    let names: Vec<_> = sections
        .iter()
        .filter(|(_, block)| block.contains("steps.identity.outputs"))
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(names, ["asr-performance", "bench", "speaker-performance"]);
    assert!(sections["bench"].contains("performance-identity check \"$SHARD\""));
    assert!(sections["bench"].contains("performance-identity record \"$SHARD\""));
    assert!(sections["bench"].contains("true:skipped:skipped) test \"$SHARD\" != pilot"));
    assert!(sections["bench"].contains("false:success:success)"));
    let coverage = sections["coverage-e2e"];
    for fragment in [
        "if: inputs.full",
        "actions/checkout@v7",
        "dtolnay/rust-toolchain@stable",
        "Swatinem/rust-cache@v2",
        "actions/cache@v6",
    ] {
        assert!(coverage.contains(fragment));
    }
    assert!(!coverage.contains("performance_identity"));
    assert!(!coverage.contains("performance-identity"));
}
