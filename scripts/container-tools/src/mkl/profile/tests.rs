use super::*;

#[test]
fn test_safe_member_path_boundaries() {
    assert!(safe_relative("locale/en_US/mkl_msg.cat"));
    for name in ["", "/file", "../file", "folder//file", "folder\\file"] {
        assert!(!safe_relative(name));
    }
}

#[test]
fn test_pin_is_exact_sha256_and_nonempty_size() {
    let mut pin = Pin {
        file: "library.so".into(),
        bytes: 1,
        sha256: "a".repeat(64),
    };
    assert!(pin.valid());
    pin.bytes = 0;
    assert!(!pin.valid());
    pin.bytes = 1;
    pin.sha256 = "z".repeat(64);
    assert!(!pin.valid());
}
