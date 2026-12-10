use super::*;
use std::io::Cursor;

fn pin(data: &[u8]) -> Pin {
    Pin {
        file: "artifact".into(),
        bytes: data.len() as u64,
        sha256: crate::sha256(data),
    }
}

#[test]
fn test_transfer_checks_exact_size_and_digest() {
    let data = b"verified bytes";
    let pin = pin(data);
    let mut output = Vec::new();
    assert!(transfer(&mut Cursor::new(data), &mut output, &pin).is_ok());
    assert_eq!(output, data);
    for value in [
        b"short".as_slice(),
        b"verified byteS",
        b"verified bytes longer",
    ] {
        assert!(transfer(&mut Cursor::new(value), &mut io::sink(), &pin).is_err());
    }
}

#[test]
fn test_private_wheel_copy_verified_and_rewound() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.whl");
    let target = directory.path().join("copy.whl");
    let contents = b"synthetic wheel bytes";
    fs::write(&source, contents).unwrap();
    let mut file = copy_pinned(&source, &target, &pin(contents)).unwrap();
    let mut actual = Vec::new();
    file.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, contents);
    assert!(copy_pinned(&source, &target, &pin(contents)).is_err());
    assert_eq!(fs::read(target).unwrap(), contents);
}

#[test]
fn test_no_replace_publication_preserves_existing_path() {
    let root = tempfile::tempdir().unwrap();
    let staging = root.path().join("staging");
    let destination = root.path().join("runtime");
    fs::create_dir(&staging).unwrap();
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("keep"), "unchanged").unwrap();
    assert!(ensure_absent(&destination).is_err());
    assert!(publish(&staging, &destination).is_err());
    assert_eq!(
        fs::read_to_string(destination.join("keep")).unwrap(),
        "unchanged"
    );
    assert!(staging.is_dir());
}
