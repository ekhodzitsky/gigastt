//! Exercise conservative feature alias proof without compiling the full matrix.

use gigastt_feature_tools::proof::{self, CORE, SERVER};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
};

fn features() -> BTreeMap<String, Vec<String>> {
    [
        ("default", vec!["file-decode"]),
        ("a", vec!["dep:a"]),
        ("file-decode", vec!["dep:unlace"]),
        ("unlace", vec!["file-decode"]),
        ("extended-aac", vec!["file-decode"]),
        ("legacy-webm-opus", vec!["file-decode"]),
    ]
    .into_iter()
    .map(|(key, values)| {
        (
            key.to_owned(),
            values.iter().map(|value| (*value).to_owned()).collect(),
        )
    })
    .collect()
}

fn selected(value: &str) -> BTreeSet<String> {
    BTreeSet::from([value.to_owned()])
}

#[test]
fn test_alias_is_only_a_label_and_dependency_is_not_alias() {
    let graph = features();
    let alias = proof::closure(&graph, &selected("unlace"), true);
    let canonical = proof::closure(&graph, &selected("file-decode"), true);
    assert_eq!(alias, canonical);
    assert!(alias.contains("dep:unlace"));
    assert_ne!(
        canonical,
        proof::closure(&graph, &selected("legacy-webm-opus"), true)
    );
    assert_ne!(
        canonical,
        proof::closure(&graph, &selected("default"), true)
    );
}

#[test]
fn test_dedicated_feature_checks_are_witnessed() {
    let commands = proof::witness_commands();
    assert_eq!(
        commands.len(),
        proof::WITNESSES.len() + proof::FEATURE_CHECKS.len()
    );
}

#[test]
fn test_missing_coverage_fails() {
    let full = BTreeSet::from([("core".to_owned(), selected("a"))]);
    assert!(proof::compare_coverage(&full, &BTreeSet::new()).is_err());
}

#[test]
fn test_unexpected_commands_fail() {
    let manifests = BTreeMap::from([("crates/x/Cargo.toml".to_owned(), features())]);
    for text in [
        "cargo check --locked",
        "cargo check --locked --manifest-path ../Cargo.toml --no-default-features",
        "cargo check --locked --manifest-path crates/x/Cargo.toml --no-default-features --features a --release",
        "cargo check --locked --manifest-path crates/x/Cargo.toml --no-default-features --features a,a",
    ] {
        assert!(proof::parse_command(text, &manifests).is_err(), "{text}");
    }
    let (manifest, selected) = proof::parse_command(
        "cargo check --locked --manifest-path crates/x/Cargo.toml",
        &manifests,
    )
    .unwrap();
    assert_eq!(manifest, "crates/x/Cargo.toml");
    assert_eq!(selected, BTreeSet::from(["default".to_owned()]));
}

#[test]
fn test_source_alias_observation_fails() {
    for source in [
        r#"cfg!(feature = "unlace")"#,
        "cfg(feature = r#\"extended-aac\"#)",
        r#"env!("CARGO_FEATURE_EXTENDED_AAC")"#,
        "std::env::vars_os()",
        "e::vars()",
        r#"include!("alias.inc")"#,
        r#"#[path="alias.inc"] mod foo;"#,
        r#"#[path="../../../scripts/models/example.rs"] mod foo;"#,
        r#"#[path="/tmp/observer.rs"] mod foo;"#,
        r#"#[path="../../scripts/ci/feature-tools/src/lib.rs"] mod foo;"#,
    ] {
        assert!(
            proof::check_source("src/lib.rs", source.as_bytes()).is_err(),
            "{source}"
        );
    }
    assert!(
        proof::check_source(
            "src/lib.rs",
            br#"#[path="native.rs"] mod native; unlace::Reader"#
        )
        .is_ok()
    );
}

#[test]
fn test_reviewed_observer_is_hash_pinned() {
    assert!(
        proof::check_source(
            "crates/gigastt/src/model_pack/filesystem.rs",
            b"std::env::vars_os();"
        )
        .is_err()
    );
}

#[test]
fn test_tree_handles_color_and_duplicate_marker() {
    let root = env::current_dir().unwrap();
    let package = format!(
        "1gigastt-core v2.24.0 ({})",
        root.join(CORE).parent().unwrap().display()
    );
    let alias = proof::tree_rows(&format!("{package}|file-decode,unlace (*)\n"), &root).unwrap();
    let canonical = proof::tree_rows(&format!("{package}|file-decode (*)\n"), &root).unwrap();
    assert_eq!(alias, canonical);
    assert_eq!(alias, vec![(package, vec!["file-decode".to_owned()], true)]);
    assert!(
        proof::tree_command(SERVER, "unlace")
            .windows(2)
            .any(|args| args == ["--color", "never"])
    );
}

#[test]
fn test_failed_proof_runs_full_matrix_only() {
    let mut calls = 0;
    proof::run_complete_with(Err(anyhow::anyhow!("changed")), |command| {
        assert_eq!(command, proof::ORIGINAL);
        calls += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn test_compile_failure_propagates() {
    let mut calls = 0;
    let result = proof::run_complete_with(Ok((vec![], vec![])), |_| {
        calls += 1;
        anyhow::bail!("compiler failed")
    });
    assert!(result.is_err());
    assert_eq!(calls, 1);
}

#[test]
fn test_only_inert_aliases_leave_the_matrix() {
    let excluded = |cmd: &[&str]| cmd[6].split(',').map(String::from).collect::<BTreeSet<_>>();
    let mut full = excluded(proof::ORIGINAL);
    full.extend(proof::ALIASES.map(String::from));
    assert_eq!(excluded(proof::REDUCED), full);
}

#[test]
fn test_only_reviewed_tracked_includes_pass() {
    let parent = "crates/gigastt-core/src/inference/diarization/model_tests.rs";
    let child = "crates/gigastt-core/src/inference/diarization/tests/model.rs";
    let include = r#"include!("tests/model.rs");"#;
    let files = selected(child);
    let check = |text: &str| proof::check_tracked(parent, text.to_owned(), &files);
    assert!(check(include).is_ok());
    assert!(proof::check_tracked(parent, include.into(), &BTreeSet::new()).is_err());
    assert!(check(r#"include!("other.rs");"#).is_err());
    assert!(check(&format!("{include} std::env::vars_os()")).is_err());
    assert!(proof::check_tracked(child, include.into(), &files).is_err());
}
