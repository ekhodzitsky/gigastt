//! Cargo provenance and owned worktree regression fixtures.
use gigastt_revision_tools::{
    build::{build, executable_record, target_directory},
    git,
    worktrees::Worktrees,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, UNIX_EPOCH},
};

fn create_source(root: &Path, literal: &str) -> String {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname=\"revision-probe\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/main.rs"),
        format!("fn main(){{println!(\"{literal}\");}}\n"),
    )
    .unwrap();
    for name in ["Cargo.toml", "src/main.rs"] {
        let timestamp = UNIX_EPOCH + Duration::from_secs(1_600_000_000);
        fs::File::open(root.join(name))
            .unwrap()
            .set_times(
                fs::FileTimes::new()
                    .set_modified(timestamp)
                    .set_accessed(timestamp),
            )
            .unwrap();
    }
    git(root, &["init", "-q"]).unwrap();
    git(root, &["add", "."]).unwrap();
    git(
        root,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            literal,
        ],
    )
    .unwrap();
    git(root, &["rev-parse", "HEAD"]).unwrap()
}

#[test]
fn test_executable_outside_revision_target_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let binary = root.join("other/probe");
    fs::create_dir_all(binary.parent().unwrap()).unwrap();
    fs::write(&binary, b"wrong revision").unwrap();
    let result = executable_record(&binary, &root.join("candidate"));
    assert!(result.unwrap_err().to_string().contains("outside"));
}

#[cfg(unix)]
#[test]
fn test_symlink_escape_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("candidate");
    fs::create_dir(&target).unwrap();
    let outside = directory.path().join("base-probe");
    fs::write(&outside, b"base").unwrap();
    std::os::unix::fs::symlink(&outside, target.join("probe")).unwrap();
    assert!(
        executable_record(&target.join("probe"), &target)
            .unwrap_err()
            .to_string()
            .contains("outside")
    );
}

#[test]
fn test_identical_package_and_mtime_execute_distinct_revisions() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut records = Vec::new();
    for (label, literal) in [("base", "BASE"), ("candidate", "HEAD")] {
        let source = root.join(label);
        let revision = create_source(&source, literal);
        let target = target_directory(&root.join("builds"), label, &revision).unwrap();
        let args = ["build", "--offline"].map(str::to_owned);
        let record = build(
            &source,
            &target,
            &args,
            &root.join(format!("{label}.jsonl")),
        )
        .unwrap();
        assert_eq!(record.source_revision, revision);
        assert_eq!(record.executables.len(), 1);
        let executable = &record.executables[0].file;
        let output = Command::new(&executable.path).output().unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), literal);
        assert_eq!(
            *executable,
            executable_record(&executable.path, &target).unwrap()
        );
        records.push(record);
    }
    assert_ne!(records[0].target_dir, records[1].target_dir);
    assert_ne!(
        records[0].executables[0].file.sha256,
        records[1].executables[0].file.sha256
    );
}

#[test]
fn test_targets_remain_separate_for_same_revision() {
    let root = PathBuf::from("/tmp/builds");
    let revision = "a".repeat(40);
    assert_ne!(
        target_directory(&root, "base", &revision).unwrap(),
        target_directory(&root, "candidate", &revision).unwrap()
    );
    assert!(target_directory(&root, "../other", &revision).is_err());
    assert!(target_directory(&root, "base", "HEAD").is_err());
}

fn check_sources(names: &[PathBuf; 2], revisions: [String; 2], root: &Path) {
    for (path, revision) in names.iter().zip(revisions) {
        assert_ne!(path, root);
        assert!(git(path, &["status", "--porcelain"]).unwrap().is_empty());
        assert_eq!(git(path, &["rev-parse", "HEAD"]).unwrap(), revision);
    }
}

#[test]
fn test_detached_worktrees_preserve_dirty_checkout_and_cleanup_after_failure() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("checkout");
    let base = create_source(&root, "BASE");
    fs::write(root.join("src/main.rs"), "fn main(){}\n").unwrap();
    git(
        &root,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qam",
            "candidate",
        ],
    )
    .unwrap();
    let candidate = git(&root, &["rev-parse", "HEAD"]).unwrap();
    let sentinel = b"working copy sentinel";
    fs::write(root.join("src/main.rs"), sentinel).unwrap();
    let worktrees = Worktrees::create(&root, [&base, &candidate], "revision-test-").unwrap();
    let names = worktrees.sources().map(Path::to_path_buf);
    check_sources(&names, [base, candidate], &root);
    assert!(
        worktrees
            .complete::<()>(Err(anyhow::anyhow!("measurement failed")))
            .is_err()
    );
    assert!(names.iter().all(|path| !path.exists()));
    assert_eq!(fs::read(root.join("src/main.rs")).unwrap(), sentinel);
    assert_eq!(
        git(&root, &["worktree", "list", "--porcelain"])
            .unwrap()
            .lines()
            .filter(|line| line.starts_with("worktree "))
            .count(),
        1
    );
}

#[cfg(unix)]
#[test]
fn test_role_target_symlink_alias_rejected_before_build() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let revision = "a".repeat(40);
    let base = target_directory(root, "base", &revision).unwrap();
    fs::create_dir_all(&base).unwrap();
    std::os::unix::fs::symlink(root.join("base"), root.join("candidate")).unwrap();
    assert!(target_directory(root, "candidate", &revision).is_err());
}

#[test]
fn test_streaming_and_memory_sha256_match_million_a_vector() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("input");
    let bytes = vec![b'a'; 1_000_000];
    fs::write(&file, &bytes).unwrap();
    let expected = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
    assert_eq!(gigastt_revision_tools::digest(&bytes), expected);
    assert_eq!(gigastt_revision_tools::sha(&file).unwrap(), expected);
}
