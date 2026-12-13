use super::*;
use crate::ENCODER;

#[test]
fn test_name_validator_rejects_outside_flat_allowlist() {
    // Test the validation boundary directly; no filesystem writes or extraction.
    for name in [
        "unexpected.txt",
        "nested/model.txt",
        "nested\\model.txt",
        "/model.txt",
        "../model.txt",
    ] {
        let mut field = [0; 100];
        field[..name.len()].copy_from_slice(name.as_bytes());
        assert!(name_field(&field).is_err());
    }
}

#[test]
fn test_regular_member_type_validator_rejects_links_and_extensions() {
    assert!(regular_type(b'0'));
    for kind in *b"125xS" {
        assert!(!regular_type(kind));
    }
}

#[test]
fn test_member_bounds_checked_before_extraction() {
    assert!(validate_size("manifest.toml", 0).is_err());
    assert!(validate_size("manifest.toml", 64 * 1024 + 1).is_err());
    assert!(validate_size("SHA256SUMS", 4097).is_err());
    assert!(validate_size(ENCODER, MAX_ARCHIVE_BYTES + 1).is_err());
}
