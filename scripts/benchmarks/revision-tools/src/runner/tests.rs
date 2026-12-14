use super::*;

#[test]
fn test_runner_targets_are_new_and_bound_to_one_attempt() {
    let dir = tempfile::tempdir().unwrap();
    let revision = "a".repeat(40);
    let role = |name: &str, commit: &str, run: &str| Target::new(dir.path(), name, commit, run);
    let base = role("base", &revision, "1:1").unwrap();
    let candidate = role("candidate", &revision, "1:1").unwrap();
    assert!(base.verify().is_err());
    base.create().unwrap();
    candidate.create().unwrap();
    assert_ne!(base.path, candidate.path);
    assert!(base.create().is_err());
    assert!(
        role("base", &"b".repeat(40), "1:1")
            .unwrap()
            .verify()
            .is_err()
    );
    assert!(role("base", &revision, "1:2").unwrap().verify().is_err());
    assert!(role("../escape", &revision, "1:1").is_err());
    assert!(role("base", "HEAD", "1:1").is_err());
    fs::copy(candidate.path.join("revision"), base.path.join("revision")).unwrap();
    assert!(base.verify().is_err());
}
