use super::*;
use std::io::{Cursor, Write};
use zip::{ZipWriter, write::SimpleFileOptions};

const MEMBER: &str = "mkl-2024.2.0.data/data/lib/libmkl_intel_lp64.so.2";
const CONTENTS: &[u8] = b"synthetic library";

fn record_line(name: &str, bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = URL_SAFE_NO_PAD.encode(Sha256::digest(bytes));
    format!("{name},sha256={digest},{}\n", bytes.len())
}

fn fixture() -> ZipArchive<Cursor<Vec<u8>>> {
    let mut builder = ZipWriter::new(Cursor::new(Vec::new()));
    builder
        .start_file(MEMBER, SimpleFileOptions::default())
        .unwrap();
    builder.write_all(CONTENTS).unwrap();
    builder
        .start_file(format!("{METADATA}RECORD"), SimpleFileOptions::default())
        .unwrap();
    builder
        .write_all(record_line(MEMBER, CONTENTS).as_bytes())
        .unwrap();
    let source = builder.finish().unwrap();
    ZipArchive::new(source).unwrap()
}

#[test]
fn test_record_digest_and_exact_member_extraction() {
    let mut archive = fixture();
    let record = read_record(&mut archive).unwrap();
    let pin = record.pin(MEMBER, 100).unwrap();
    assert_eq!(pin.sha256, crate::sha256(CONTENTS));
    assert_eq!(pin.bytes, CONTENTS.len() as u64);
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("lib.so");
    extract_member(&mut archive, MEMBER, &pin, &output).unwrap();
    assert_eq!(fs::read(&output).unwrap(), CONTENTS);
    assert!(extract_member(&mut archive, MEMBER, &pin, &output).is_err());
}

#[test]
fn test_record_rejects_duplicate_missing_and_invalid_pins() {
    let line = record_line(MEMBER, CONTENTS);
    assert!(Record::parse(format!("{line}{line}").as_bytes()).is_err());
    let record = Record::parse(line.as_bytes()).unwrap();
    assert!(record.pin("missing", 100).is_err());
    assert!(record.pin(MEMBER, 1).is_err());
    let invalid = Record::parse(format!("{MEMBER},sha256=invalid,20\n").as_bytes()).unwrap();
    assert!(invalid.pin(MEMBER, 100).is_err());
}

#[test]
fn test_member_rejects_wrong_size_and_hash() {
    let mut archive = fixture();
    let record = read_record(&mut archive).unwrap();
    let mut pin = record.pin(MEMBER, 100).unwrap();
    let root = tempfile::tempdir().unwrap();
    pin.bytes -= 1;
    let output = root.path().join("wrong-size");
    assert!(extract_member(&mut archive, MEMBER, &pin, &output).is_err());
    assert!(!output.exists());
    let mut pin = record.pin(MEMBER, 100).unwrap();
    pin.sha256 = "0".repeat(64);
    assert!(
        extract_member(
            &mut archive,
            MEMBER,
            &pin,
            &root.path().join("wrong-digest")
        )
        .is_err()
    );
}
