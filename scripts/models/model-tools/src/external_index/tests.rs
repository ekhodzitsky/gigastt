//! Verify canonical ordering, newline policy and rejection of invalid inputs.
use super::*;

#[test]
fn canonical_small_inventory_and_streaming_lf() {
    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("test_z"), b"z").unwrap();
    fs::write(temp.path().join("test_a"), b"a").unwrap();
    let encoded = format!(
        "{{\"test_a\":{{\"bytes\":1,\"sha256\":\"{}\"}},\"test_z\":{{\"bytes\":1,\"sha256\":\"{}\"}}}}\n",
        crate::hex(&Sha256::digest(b"a")),
        crate::hex(&Sha256::digest(b"z"))
    );
    let checksum = crate::hex(&Sha256::digest(encoded.as_bytes())).leak();
    let profile = Profile {
        count: 2,
        bytes: 2,
        sha256: checksum,
        prefix: "test_",
        newline: true,
    };
    assert_eq!(inventory(temp.path(), profile).unwrap(), encoded.as_bytes());
    assert!(
        inventory(
            temp.path(),
            Profile {
                newline: false,
                ..profile
            }
        )
        .is_err()
    );
}

#[test]
fn invalid_count_or_size_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let profile = Profile {
        count: 1,
        bytes: 1,
        sha256: "",
        prefix: "test_",
        newline: false,
    };
    assert!(inventory(temp.path(), profile).is_err());
    fs::write(temp.path().join("test_a"), b"").unwrap();
    assert!(inventory(temp.path(), profile).is_err());
    fs::write(temp.path().join("test_a"), b"xx").unwrap();
    assert!(inventory(temp.path(), profile).is_err());
}
