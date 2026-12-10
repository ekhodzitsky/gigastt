use super::*;
use crate::digest::{hash_bytes, hash_reader};
use std::{fs::File, io::Read};

struct Fixture {
    root: tempfile::TempDir,
    encoder: PathBuf,
    vocab: PathBuf,
    archive: PathBuf,
    pins: Pins,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let encoder = root.path().join("source.onnx");
        let vocab = root.path().join("vocab.txt");
        let archive = root.path().join("pack.tar.gz");
        fs::write(&encoder, b"synthetic test weights\x00\x01").unwrap();
        fs::write(&vocab, b"a 0\n<blk> 1\n").unwrap();
        let pins = Pins {
            encoder: digest(&encoder),
            vocab: digest(&vocab),
        };
        build_archive_with_pins(&encoder, &vocab, &archive, &pins).unwrap();
        Self {
            root,
            encoder,
            vocab,
            archive,
            pins,
        }
    }

    fn destination(&self) -> PathBuf {
        self.root.path().join("installed")
    }

    fn install(&self, archive: &Path) -> Result<PathBuf> {
        install_archive(archive, &digest(archive), &self.destination())
    }

    fn modified(&self, edit: impl FnOnce(&mut Vec<Payload>)) -> PathBuf {
        let mut members = payloads(&self.encoder, &self.vocab, &self.pins).unwrap();
        edit(&mut members);
        let path = self.root.path().join("modified.tar.gz");
        write_archive(File::create(&path).unwrap(), &members).unwrap();
        path
    }

    fn assert_rejected(&self, archive: &Path) {
        assert!(self.install(archive).is_err());
        assert!(!self.destination().exists());
    }
}

fn digest(path: &Path) -> String {
    hash_reader(&mut File::open(path).unwrap(), MAX_ARCHIVE_BYTES)
        .unwrap()
        .1
}

#[test]
fn test_roundtrip_installs_only_three_runtime_files() {
    let fixture = Fixture::new();
    let installed = fixture.install(&fixture.archive).unwrap();
    let names: std::collections::BTreeSet<_> = fs::read_dir(&installed)
        .unwrap()
        .map(|item| item.unwrap().file_name().into_string().unwrap())
        .collect();
    let expected = RUNTIME_FILES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(names, expected);
    assert_eq!(
        fs::read(installed.join(ENCODER)).unwrap(),
        fs::read(fixture.encoder).unwrap()
    );
    assert_eq!(
        fs::read(installed.join("manifest.toml")).unwrap(),
        MANIFEST.as_bytes()
    );
}

#[test]
fn test_rebuild_is_byte_identical() {
    let fixture = Fixture::new();
    let second = fixture.root.path().join("second.tar.gz");
    build_archive_with_pins(&fixture.encoder, &fixture.vocab, &second, &fixture.pins).unwrap();
    assert_eq!(
        fs::read(fixture.archive).unwrap(),
        fs::read(second).unwrap()
    );
}

#[test]
fn test_archive_metadata_is_fixed_and_contains_no_companion() {
    let fixture = Fixture::new();
    let bytes = fs::read(&fixture.archive).unwrap();
    assert_eq!(&bytes[..10], &[0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 255]);
    let mut reader = flate2::read::GzDecoder::new(bytes.as_slice());
    let mut tar = Vec::new();
    reader.read_to_end(&mut tar).unwrap();
    // Fixed legacy Python USTAR serialization, independent of gzip implementation.
    assert_eq!(tar.len(), 10240);
    assert_eq!(
        hash_bytes(&tar),
        "f65cbf7db9c8f546b55c288b5ab9c7934b6cd0c74317606d362145f6c4882e53"
    );
}

#[test]
fn test_builder_rejects_unpinned_source_and_existing_archive() {
    let fixture = Fixture::new();
    assert!(
        build_archive(
            &fixture.encoder,
            &fixture.vocab,
            &fixture.root.path().join("wrong.tar.gz")
        )
        .is_err()
    );
    let before = fs::read(&fixture.archive).unwrap();
    assert!(
        build_archive_with_pins(
            &fixture.encoder,
            &fixture.vocab,
            &fixture.archive,
            &fixture.pins
        )
        .is_err()
    );
    assert_eq!(before, fs::read(fixture.archive).unwrap());
}

#[test]
fn test_wrong_archive_digest_leaves_no_destination() {
    let fixture = Fixture::new();
    assert!(install_archive(&fixture.archive, &"0".repeat(64), &fixture.destination()).is_err());
    assert!(!fixture.destination().exists());
}

#[test]
fn test_corrupted_archive_with_matching_outer_digest_rejected() {
    let fixture = Fixture::new();
    let mut data = fs::read(&fixture.archive).unwrap();
    let middle = data.len() / 2;
    data[middle] ^= 0xff;
    fs::write(&fixture.archive, data).unwrap();
    fixture.assert_rejected(&fixture.archive);
}

#[test]
fn test_internal_digest_mismatch_rejected() {
    let fixture = Fixture::new();
    let modified = fixture.modified(|entries| {
        let member = entries
            .iter_mut()
            .find(|member| member.name == ENCODER)
            .unwrap();
        *member = Payload::from_bytes(ENCODER, b"different miniature model".to_vec());
    });
    fixture.assert_rejected(&modified);
}

#[test]
fn test_duplicate_member_rejected() {
    let fixture = Fixture::new();
    let modified =
        fixture.modified(|entries| entries.push(Payload::from_bytes(VOCAB, b"a 0\n".to_vec())));
    fixture.assert_rejected(&modified);
}

#[test]
fn test_missing_member_rejected() {
    let fixture = Fixture::new();
    let modified = fixture.modified(|entries| {
        entries.pop();
    });
    fixture.assert_rejected(&modified);
}

#[test]
fn test_existing_nonempty_destination_preserved() {
    let fixture = Fixture::new();
    let target = fixture.destination();
    fs::create_dir(&target).unwrap();
    fs::write(target.join("keep"), "unchanged").unwrap();
    assert!(fixture.install(&fixture.archive).is_err());
    assert_eq!(
        fs::read_to_string(target.join("keep")).unwrap(),
        "unchanged"
    );
    assert_eq!(fs::read_dir(target).unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn test_symlink_destination_rejected() {
    let fixture = Fixture::new();
    let target = fixture.destination();
    std::os::unix::fs::symlink(fixture.root.path().join("absent"), &target).unwrap();
    assert!(fixture.install(&fixture.archive).is_err());
    assert!(target.is_symlink());
}

#[test]
fn test_empty_destination_supported() {
    let fixture = Fixture::new();
    fs::create_dir(fixture.destination()).unwrap();
    assert!(
        fixture
            .install(&fixture.archive)
            .unwrap()
            .join(ENCODER)
            .is_file()
    );
}

#[test]
fn test_invalid_manifest_layout_rejected_even_with_updated_inner_hash() {
    let fixture = Fixture::new();
    let modified = fixture.modified(|entries| {
        let item = entries
            .iter_mut()
            .find(|member| member.name == "manifest.toml")
            .unwrap();
        *item = Payload::from_bytes("manifest.toml", b"architecture = \"rnnt\"\n".to_vec());
        let checksums = entries
            .iter()
            .filter(|p| p.name != "SHA256SUMS")
            .map(|p| format!("{}  {}\n", p.sha256, p.name))
            .collect::<String>();
        let sums = entries
            .iter_mut()
            .find(|member| member.name == "SHA256SUMS")
            .unwrap();
        *sums = Payload::from_bytes("SHA256SUMS", checksums.into_bytes());
    });
    fixture.assert_rejected(&modified);
}

#[test]
fn test_existing_checksum_is_preserved_without_archive_publication() {
    let fixture = Fixture::new();
    let output = fixture.root.path().join("new.tar.gz");
    let sidecar = sidecar_path(&output).unwrap();
    fs::write(&sidecar, "keep this").unwrap();
    assert!(
        build_archive_with_pins(&fixture.encoder, &fixture.vocab, &output, &fixture.pins).is_err()
    );
    assert!(!output.exists());
    assert_eq!(fs::read_to_string(sidecar).unwrap(), "keep this");
}

#[test]
fn test_invalid_archive_preserves_existing_empty_destination() {
    let fixture = Fixture::new();
    let destination = fixture.destination();
    fs::create_dir(&destination).unwrap();
    assert!(install_archive(&fixture.archive, &"0".repeat(64), &destination).is_err());
    assert!(destination.is_dir());
    assert_eq!(fs::read_dir(destination).unwrap().count(), 0);
}

#[test]
fn test_published_sidecar_matches_actual_archive_digest() {
    let fixture = Fixture::new();
    assert_eq!(
        fs::read_to_string(sidecar_path(&fixture.archive).unwrap()).unwrap(),
        format!("{}  pack.tar.gz\n", digest(&fixture.archive))
    );
}
