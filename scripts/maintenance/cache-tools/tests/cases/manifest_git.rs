//! Manifest schema, private failure diagnostics and real worktree registrations.

use super::common::Fixture;
use gigastt_cache_tools::{read_manifest, read_worktrees};
use serde_json::json;
use std::{fs, path::Path, process::Command};

#[test]
fn test_manifest_rejects_duplicate_unknown_and_missing_fields() {
    let fixture = Fixture::new();
    let path = fixture.root.join("inventory.json");
    fs::write(&path, fixture.manifest.to_string()).unwrap();
    assert_eq!(
        serde_json::to_value(read_manifest(&path).unwrap()).unwrap(),
        fixture.manifest
    );
    fs::write(
        &path,
        r#"{"schema":1,"schema":1,"external_roots":[],"targets":[]}"#,
    )
    .unwrap();
    assert!(read_manifest(&path).is_err());
    let mut manifest = fixture.manifest.clone();
    manifest["targets"][0]
        .as_object_mut()
        .unwrap()
        .remove("ownership_receipt");
    fs::write(&path, manifest.to_string()).unwrap();
    assert!(read_manifest(&path).is_err());
    manifest["targets"][0]["ownership_receipt"] = serde_json::Value::Null;
    fs::write(&path, manifest.to_string()).unwrap();
    assert!(read_manifest(&path).is_ok());
    for invalid in [
        "relative",
        "/path//dir",
        "/path/../dir",
        "/path/./dir",
        "/path/dir/",
    ] {
        manifest["targets"][0]["directory"] = json!(invalid);
        fs::write(&path, manifest.to_string()).unwrap();
        assert!(read_manifest(&path).is_err());
    }
}

fn git(repo: &Path, args: &[&str]) -> String {
    let mut command = Command::new("git");
    command.arg("-C").arg(repo).args(args);
    // A hook's repository-local environment must not redirect the fixture.
    for (key, _) in std::env::vars_os().filter(|(key, _)| key.to_string_lossy().starts_with("GIT_"))
    {
        command.env_remove(key);
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().into()
}

#[test]
fn test_worktree_registry_and_locked_registration() {
    let fixture = Fixture::new();
    let repo = fixture.root.join("repo");
    fs::create_dir(&repo).unwrap();
    git(&repo, &["init", "-q"]);
    git(&repo, &["config", "user.email", "test@example.invalid"]);
    git(&repo, &["config", "user.name", "Test"]);
    git(&repo, &["config", "core.hooksPath", "/dev/null"]);
    let project = repo.join("crates/gigastt-core");
    fs::create_dir_all(&project).unwrap();
    fs::write(
        project.join("Cargo.toml"),
        "[package]\nname = \"gigastt-core\"\n",
    )
    .unwrap();
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-qm", "fixture"]);
    let rev = git(&repo, &["rev-parse", "HEAD"]);
    let linked = fixture.root.join("linked tree");
    git(
        &repo,
        &[
            "worktree",
            "add",
            "--detach",
            linked.to_str().unwrap(),
            &rev,
        ],
    );
    let worktrees = read_worktrees(&repo).unwrap();
    assert_eq!(worktrees.len(), 2);
    assert_eq!(worktrees[&repo], Some(rev.clone()));
    assert_eq!(worktrees[&linked], Some(rev));
    git(&repo, &["worktree", "lock", linked.to_str().unwrap()]);
    assert_eq!(read_worktrees(&repo).unwrap()[&linked], None);
}

#[test]
fn test_cli_failure_does_not_disclose_local_paths() {
    let fixture = Fixture::new();
    let missing = fixture.root.join("private-manifest.json");
    let output = Command::new(env!("CARGO_BIN_EXE_build-cache-inventory"))
        .args(["--repo"])
        .arg(&fixture.owner)
        .args(["--manifest"])
        .arg(missing)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert_eq!(
        String::from_utf8(output.stderr).unwrap(),
        "Inventory could not be completed; check local manifest, repository and scan limits.\n"
    );
}
