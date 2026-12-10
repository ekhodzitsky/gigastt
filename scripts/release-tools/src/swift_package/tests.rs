//! Preserve exact manifest formatting and reject malformed update inputs.
use super::*;

#[test]
fn update_is_idempotent_and_changes_only_the_target() {
    let source = "    // url: placeholder\n    url: \"old\",\n    checksum: \"old\"\n";
    let url =
        "https://github.com/owner/project/releases/download/v2.24.0/GigasttFFI.xcframework.zip";
    let checksum = "a".repeat(64);
    let changed = rewrite(source, url, &checksum).unwrap();
    assert_eq!(
        changed,
        format!("    // url: placeholder\n    url: \"{url}\",\n    checksum: \"{checksum}\"\n")
    );
    assert_eq!(rewrite(&changed, url, &checksum).unwrap(), changed);
}

#[test]
fn wrong_or_duplicate_fields_preserve_original_file() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("Package.swift");
    let original = "url: \"old\"\nchecksum: \"old\"\nchecksum: \"duplicate\"\n";
    fs::write(&path, original).unwrap();
    assert!(update(&path, "https://example.com/new.zip", &"a".repeat(64)).is_err());
    assert!(update(&path, "http://example.com/new.zip", &"a".repeat(64)).is_err());
    assert!(update(&path, "https://example.com/new.zip", "invalid").is_err());
    assert_eq!(fs::read_to_string(path).unwrap(), original);
}
