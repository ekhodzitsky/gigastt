//! Qualification and read-only traversal regression coverage.
#[path = "cases/activity.rs"]
mod activity;
mod common;
#[path = "cases/manifest_git.rs"]
mod manifest_git;
use common::{Fixture, MARKER, REVISION, assert_reason, reference};
use gigastt_cache_tools::Limits;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{MetadataExt, symlink},
};

#[test]
fn test_completed_candidate_only_for_manual_review() {
    let fixture = Fixture::new();
    let report = fixture.report(false);
    let row = &report["targets"][0];
    assert_eq!(row["classification"], "candidate_for_manual_review");
    assert_eq!(row["reasons"], json!([]));
    assert_eq!(report["read_only"], true);
    assert_eq!(report["candidate_is_not_deletion_authorization"], true);
    assert!(
        row["allocated_unique_bytes"].as_u64().unwrap()
            >= fixture.target.join("object.o").metadata().unwrap().blocks() * 512
    );
    assert!(row["filesystem_available_bytes"].as_u64().unwrap() > 0);
    assert!(!report.to_string().contains(fixture.root.to_str().unwrap()));
    let local = fixture.report(true);
    assert_eq!(local["targets"][0]["directory"], json!(fixture.target));
    assert_eq!(
        local["targets"][0]["proof_receipts"],
        json!([reference(&fixture.receipt)])
    );
    assert_eq!(
        fs::read(fixture.target.join("object.o")).unwrap(),
        b"build-only"
    );
}

#[test]
fn test_owner_and_consumer_states_and_registration() {
    let mut fixture = Fixture::new();
    for (phase, reason) in [
        ("active", "owner_active"),
        ("unknown", "owner_phase_unknown"),
    ] {
        fixture.row()["phase"] = json!(phase);
        fixture.reason(reason);
    }
    fixture.row()["phase"] = json!("completed");
    for (state, reason) in [
        ("active", "declared_consumer_active"),
        ("unknown", "declared_consumer_unknown"),
    ] {
        fixture.row()["consumer_state"] = json!(state);
        fixture.reason(reason);
    }
    fixture.row()["consumer_state"] = json!("none_known");
    fixture.row()["owners"][0]["revision"] = json!("b".repeat(40));
    fixture.reason("owner_revision_mismatch");
    fixture.row()["owners"] = json!([]);
    fixture.reason("ownership_unknown");
    fixture.row()["owners"] = json!([{"worktree":fixture.owner,"revision":REVISION},{"worktree":fixture.other_owner,"revision":REVISION}]);
    fixture.reason("shared_target");
    fixture.row()["owners"] =
        json!([{"worktree":fixture.root.join("unrelated"),"revision":REVISION}]);
    fixture.reason("unregistered_owner");
    fixture.row()["owners"] = json!([{"worktree":fixture.owner,"revision":REVISION}]);
    fixture.worktrees.insert(fixture.owner.clone(), None);
    fixture.reason("owner_registration_unusable");
}

#[test]
fn test_missing_alias_and_inside_source() {
    let mut fixture = Fixture::new();
    fixture.row()["directory"] = json!(fixture.external.join("missing"));
    fixture.reason("target_missing");
    let alias = fixture.external.join("alias");
    symlink(&fixture.target, &alias).unwrap();
    fixture.row()["directory"] = json!(alias);
    fixture.reason("target_path_not_canonical");
    fixture.row()["directory"] = json!(fixture.owner);
    fixture.reason("target_outside_declared_scope");
    assert_eq!(
        fs::read(fixture.target.join("object.o")).unwrap(),
        b"build-only"
    );
}

#[test]
fn test_symlink_hardlink_and_entry_budget() {
    let fixture = Fixture::new();
    let link = fixture.target.join("link");
    symlink(&fixture.receipt, &link).unwrap();
    fixture.reason("target_contains_symlink");
    assert_eq!(
        fs::read_to_string(&fixture.receipt).unwrap(),
        "synthetic evidence"
    );
    fs::remove_file(link).unwrap();
    fs::hard_link(
        fixture.target.join("object.o"),
        fixture.root.join("elsewhere"),
    )
    .unwrap();
    fixture.reason("external_hardlink_uncertainty");
    let report = fixture.report_with(
        false,
        Limits {
            max_entries: 1,
            ..Limits::default()
        },
    );
    assert_reason(&report["targets"][0], "target_scan_incomplete");
}

#[test]
fn test_proof_retention_and_bad_hash() {
    let mut fixture = Fixture::new();
    fixture.row()["retained_paths"] = json!([fixture.target.join("object.o")]);
    fixture.reason("retained_path_overlap");
    fixture.row()["retained_paths"] = json!([]);
    fixture.row()["restore_receipt"]["sha256"] = json!("0".repeat(64));
    fixture.reason("restore_receipt_unverified");
    fixture.row()["restore_receipt"] = reference(&fixture.receipt);
    fixture.row()["proof_receipts"] = json!([reference(&fixture.target.join("object.o"))]);
    fixture.reason("retained_path_overlap");
}

#[test]
fn test_missing_retained_artifact_disqualifies_even_outside_target() {
    let mut fixture = Fixture::new();
    fixture.row()["retained_paths"] = json!([fixture.root.join("missing")]);
    fixture.reason("retained_path_unverified");
    fixture.row()["retained_paths"] = json!([fixture.receipt]);
    assert_eq!(
        fixture.row_report()["classification"],
        "candidate_for_manual_review"
    );
}

#[test]
fn test_duplicate_directory_and_cross_target_proof() {
    let mut fixture = Fixture::new();
    let mut other = fixture.row().clone();
    fixture.manifest["targets"]
        .as_array_mut()
        .unwrap()
        .push(other.clone());
    assert!(
        fixture.report(false)["targets"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["reasons"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x == "shared_target"))
    );
    fixture.manifest["targets"].as_array_mut().unwrap().pop();
    let second = fixture.external.join("second");
    fs::create_dir(&second).unwrap();
    fs::write(second.join("CACHEDIR.TAG"), MARKER).unwrap();
    let proof = second.join("retained");
    fs::write(&proof, b"proof").unwrap();
    other["directory"] = json!(second);
    other["owners"] = json!([{"worktree":fixture.other_owner,"revision":REVISION}]);
    fixture.manifest["targets"]
        .as_array_mut()
        .unwrap()
        .push(other);
    fixture.row()["proof_receipts"]
        .as_array_mut()
        .unwrap()
        .push(reference(&proof));
    assert_reason(
        &fixture.report(false)["targets"][1],
        "retained_path_overlap",
    );
}

#[test]
fn test_alias_and_cross_target_overlap() {
    let mut fixture = Fixture::new();
    let alias = fixture.external.join("alias");
    symlink(&fixture.target, &alias).unwrap();
    let mut other = fixture.row().clone();
    other["directory"] = json!(alias);
    other["owners"] = json!([{"worktree":fixture.other_owner,"revision":REVISION}]);
    fixture.manifest["targets"]
        .as_array_mut()
        .unwrap()
        .push(other);
    for row in fixture.report(false)["targets"].as_array().unwrap() {
        assert_reason(row, "shared_target");
    }
    fixture.manifest["targets"].as_array_mut().unwrap().pop();
    fixture.row()["retained_paths"] = json!([alias.join("object.o")]);
    fixture.reason("retained_path_overlap");
}

#[test]
fn test_internal_hardlinks_count_allocated_blocks_once() {
    let fixture = Fixture::new();
    fs::hard_link(
        fixture.target.join("object.o"),
        fixture.target.join("same.o"),
    )
    .unwrap();
    let mut inodes = BTreeMap::new();
    let paths = std::iter::once(fixture.target.clone()).chain(
        fs::read_dir(&fixture.target)
            .unwrap()
            .map(|entry| entry.unwrap().path()),
    );
    for path in paths {
        let st = path.symlink_metadata().unwrap();
        inodes.insert((st.dev(), st.ino()), st.blocks() * 512);
    }
    let row = fixture.row_report();
    assert_eq!(row["allocated_unique_bytes"], inodes.values().sum::<u64>());
    assert_eq!(row["classification"], "candidate_for_manual_review");
}

#[test]
fn test_default_target_allowed_but_source_children_never_scanned() {
    let mut fixture = Fixture::new();
    fixture.manifest["external_roots"] = json!([]);
    let target = fixture.owner.join("target");
    fs::create_dir(&target).unwrap();
    fs::write(target.join("CACHEDIR.TAG"), MARKER).unwrap();
    fixture.row()["directory"] = json!(target);
    assert_eq!(
        fixture.row_report()["classification"],
        "candidate_for_manual_review"
    );
    let source = fixture.owner.join("src");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("CACHEDIR.TAG"), MARKER).unwrap();
    fixture.manifest["external_roots"] = json!([fixture.owner]);
    fixture.row()["directory"] = json!(source);
    fixture.reason("target_outside_declared_scope");
    assert_eq!(fixture.row_report()["allocated_unique_bytes"], Value::Null);
}

#[test]
fn test_source_tree_and_repository_marker_disqualify_target() {
    let mut fixture = Fixture::new();
    let target = fixture.owner.join("target");
    fs::create_dir(&target).unwrap();
    fs::write(target.join("CACHEDIR.TAG"), MARKER).unwrap();
    let nested = target.join("linked");
    fs::create_dir(&nested).unwrap();
    fixture.worktrees.insert(nested, Some(REVISION.into()));
    fixture.row()["directory"] = json!(target);
    fixture.reason("target_outside_declared_scope");
    fixture.row()["directory"] = json!(fixture.target);
    let marker = fixture.target.join(".git");
    fs::create_dir(&marker).unwrap();
    fs::write(marker.join("private"), b"never scan").unwrap();
    let row = fixture.row_report();
    assert_reason(&row, "target_contains_repository_marker");
    assert_eq!(row["target_scan_complete"], false);
}

#[test]
#[cfg(target_os = "linux")]
fn test_default_report_never_leaks_path_under_non_utf8_entry() {
    let fixture = Fixture::new();
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::OsStr::from_bytes(b"private\xff");
    fs::write(fixture.target.join(name), b"artifact").unwrap();
    let report = fixture.report(false);
    assert!(!report.to_string().contains("artifact"));
    assert_eq!(
        report["targets"][0]["classification"],
        "candidate_for_manual_review"
    );
}
