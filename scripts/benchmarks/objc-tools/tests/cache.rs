//! Self-contained cache copy and mutation checks with real filesystem identity.
use gigastt_objc_tools::pilot::cache::{copy_cache, snapshot};
use std::fs;

#[cfg(unix)]
#[test]
fn test_copy_matches_content_distinct_identity_and_replacement() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("src");
    let target = temp.path().join("dst");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("model"), b"model").unwrap();
    fs::write(source.join("meta"), b"source key").unwrap();
    std::os::unix::fs::symlink("model", source.join("link")).unwrap();
    copy_cache(&source, &target).unwrap();
    let before = snapshot(&target).unwrap();
    let original = snapshot(&source).unwrap();
    assert_eq!(before["content"], original["content"]);
    assert_ne!(before["identity"]["."], original["identity"]["."]);
    fs::write(target.join("replacement"), b"model").unwrap();
    fs::rename(target.join("replacement"), target.join("model")).unwrap();
    let after = snapshot(&target).unwrap();
    assert_eq!(before["content"], after["content"]);
    assert_ne!(before["identity"], after["identity"]);
}

#[cfg(unix)]
#[test]
fn test_external_dangling_symlink_fails_closed() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("src");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("model"), b"model").unwrap();
    std::os::unix::fs::symlink("../outside", source.join("link")).unwrap();
    assert!(snapshot(&source).is_err());
}
