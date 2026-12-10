//! Verified downloads preserve existing destinations and reject bad hashes.
use super::*;
use crate::digest;

#[test]
fn invalid_source_or_existing_target_is_preserved() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let destination = root.path().join("target");
    fs::write(&source, b"wrong").unwrap();
    let url = format!("file://{}", source.display());
    let checksum = "0".repeat(64);
    assert!(fetch(&url, &destination, &checksum).is_err());
    assert!(!destination.exists());
    fs::write(&destination, b"keep").unwrap();
    assert!(fetch(&url, &destination, &checksum).is_err());
    assert_eq!(fs::read(&destination).unwrap(), b"keep");
}

#[test]
fn verified_source_is_cached() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let destination = root.path().join("target");
    fs::write(&source, b"correct").unwrap();
    let url = format!("file://{}", source.display());
    let checksum = digest(&source).unwrap();
    fetch(&url, &destination, &checksum).unwrap();
    fs::remove_file(source).unwrap();
    fetch(&url, &destination, &checksum).unwrap();
    assert_eq!(digest(&destination).unwrap(), checksum);
}
