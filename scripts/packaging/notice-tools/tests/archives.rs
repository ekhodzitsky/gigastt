mod common;

use common::{Fixture, PAYLOAD, assert_notices};
use gigastt_notice_tools::{check_archive, stage};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

fn archive(fixture: &Fixture, prefix: &str, target: &Path, omit: Option<&str>) {
    let mut zip = ZipWriter::new(File::create(target).unwrap());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, _) in PAYLOAD {
        if omit == Some(name) {
            continue;
        }
        zip.start_file(format!("{prefix}{name}"), options).unwrap();
        zip.write_all(&std::fs::read(fixture.source(name)).unwrap())
            .unwrap();
    }
    zip.finish().unwrap();
}

fn add_member(target: &Path, path: &str, data: &[u8]) {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(target)
        .unwrap();
    let mut zip = ZipWriter::new_append(file).unwrap();
    zip.start_file(path, SimpleFileOptions::default()).unwrap();
    zip.write_all(data).unwrap();
    zip.finish().unwrap();
}

#[test]
fn test_binding_archive_prefixes() {
    let fixture = Fixture::new();
    let target = fixture.root.join("archive.zip");
    for prefix in ["", "assets/", "GigasttFFI.xcframework/"] {
        archive(&fixture, prefix, &target, None);
        check_archive(&fixture.root, &target, prefix).unwrap();
    }
    assert!(check_archive(&fixture.root, &target, "wrong/").is_err());
    let stage_dir = fixture.root.join("staged");
    stage(&fixture.root, &stage_dir).unwrap();
    assert_notices(&stage_dir);
}

#[test]
fn test_missing_damaged_and_duplicate_notice_members_are_rejected() {
    let fixture = Fixture::new();
    let target = fixture.root.join("archive.zip");
    for (name, _) in PAYLOAD {
        archive(&fixture, "", &target, Some(name));
        assert!(
            check_archive(&fixture.root, &target, "").is_err(),
            "missing {name}"
        );
        add_member(&target, name, b"wrong bytes");
        assert!(
            check_archive(&fixture.root, &target, "").is_err(),
            "damaged {name}"
        );
        archive(&fixture, "", &target, None);
        write_duplicate(&target, name, &std::fs::read(fixture.source(name)).unwrap());
        assert!(
            check_archive(&fixture.root, &target, "").is_err(),
            "duplicate {name}"
        );
    }
}

fn write_duplicate(target: &Path, name: &str, data: &[u8]) {
    // The ZIP writer itself forbids duplicate filenames. Replace the placeholder
    // name in both headers of this synthetic duplicate test member.
    let placeholder = "X".repeat(name.len());
    add_member(target, &placeholder, data);
    let mut bytes = Vec::new();
    File::open(target).unwrap().read_to_end(&mut bytes).unwrap();
    let mut count = 0;
    for index in 0..=bytes.len() - name.len() {
        if bytes[index..].starts_with(placeholder.as_bytes()) {
            bytes[index..index + name.len()].copy_from_slice(name.as_bytes());
            count += 1;
        }
    }
    assert_eq!(count, 2);
    std::fs::write(target, bytes).unwrap();
}

#[test]
fn test_unrelated_duplicate_member_is_not_a_notice() {
    let fixture = Fixture::new();
    let target = fixture.root.join("archive.zip");
    archive(&fixture, "", &target, None);
    add_member(&target, "other", b"other");
    write_duplicate(&target, "other", b"other");
    check_archive(&fixture.root, &target, "").unwrap();
}
