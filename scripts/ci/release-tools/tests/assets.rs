//! Verify exact inventory and fail-before-write checksum normalization.
use gigastt_release_tools::assets;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const TAG: &str = "v2.23.0";
const WINDOWS: &str = "gigastt-2.23.0-x86_64-pc-windows-msvc.tar.gz";

struct Fixture {
    directory: tempfile::TempDir,
    names: Vec<String>,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let names = assets::binary_names(TAG).unwrap();
        assert_eq!(names.len(), 10);
        let fixture = Self { directory, names };
        for name in &fixture.names {
            fs::write(fixture.root().join(name), fixture.payload(name)).unwrap();
            fs::write(fixture.sidecar(name), fixture.canonical(name)).unwrap();
        }
        fs::write(
            fixture.sidecar(WINDOWS),
            fixture.canonical(WINDOWS).replace("  ", " *"),
        )
        .unwrap();
        fixture
    }

    fn root(&self) -> &Path {
        self.directory.path()
    }

    fn sidecar(&self, name: &str) -> PathBuf {
        self.root().join(format!("{name}.sha256"))
    }

    fn payload(&self, name: &str) -> Vec<u8> {
        let mut bytes = b"fixture\r\n\x00\xff".to_vec();
        bytes.extend(name.as_bytes());
        bytes
    }

    fn canonical(&self, name: &str) -> String {
        format!("{:x}  {name}\n", Sha256::digest(self.payload(name)))
    }

    fn assert_payloads(&self) {
        for name in &self.names {
            assert_eq!(
                fs::read(self.root().join(name)).unwrap(),
                self.payload(name)
            );
        }
    }
}

#[test]
fn test_list_complete_and_signed() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let names = [
        "app.tar.gz",
        "app.tar.gz.sha256",
        "app.deb",
        "SHA256SUMS.txt",
        "app.cdx.json",
    ];
    for name in names {
        fs::write(root.join(name), "fixture").unwrap();
    }
    fs::write(root.join("unrelated.minisig"), "stale").unwrap();
    assert_eq!(
        assets::assets(root, false).unwrap(),
        names.map(|name| root.join(name))
    );
    for name in names.into_iter().filter(|name| !name.ends_with(".sha256")) {
        fs::write(root.join(format!("{name}.minisig")), "signature").unwrap();
    }
    assert_eq!(assets::assets(root, true).unwrap().len(), 9);
    fs::remove_file(root.join("app.deb.minisig")).unwrap();
    assert!(assets::assets(root, true).is_err());
    for name in names {
        fs::remove_file(root.join(name)).unwrap();
        assert!(assets::assets(root, false).is_err(), "{name}");
        fs::write(root.join(name), "fixture").unwrap();
    }
}

#[test]
fn test_normalize_exact_binary_and_crlf_sidecars() {
    let fixture = Fixture::new();
    let name = &fixture.names[0];
    fs::write(
        fixture.sidecar(name),
        fixture.canonical(name).replace('\n', "\r\n"),
    )
    .unwrap();
    assets::normalize(fixture.root(), TAG).unwrap();
    for name in &fixture.names {
        assert_eq!(
            fs::read_to_string(fixture.sidecar(name)).unwrap(),
            fixture.canonical(name)
        );
    }
    fixture.assert_payloads();
    assets::normalize(fixture.root(), TAG).unwrap();
    assert_eq!(fs::read_dir(fixture.root()).unwrap().count(), 20);
}

#[test]
fn test_bad_sidecar_does_not_normalize_good_asset() {
    let fixture = Fixture::new();
    let name = fixture.names.last().unwrap();
    let good = fs::read(fixture.sidecar(WINDOWS)).unwrap();
    let canonical = fixture.canonical(name);
    for raw in [
        format!("{}{}", "0".repeat(64), &canonical[64..]),
        canonical.replace(name, "another.deb"),
        canonical.replace("  ", " ?"),
        canonical.replace("  ", "  ./"),
        canonical.trim_end().to_owned(),
        format!("{canonical}{canonical}"),
        format!("{canonical}\n"),
        canonical.replace('\n', " \n"),
        canonical.to_uppercase(),
    ] {
        fs::write(fixture.sidecar(name), &raw).unwrap();
        assert!(assets::normalize(fixture.root(), TAG).is_err());
        assert_eq!(fs::read(fixture.sidecar(WINDOWS)).unwrap(), good);
        assert_eq!(fs::read_to_string(fixture.sidecar(name)).unwrap(), raw);
        fixture.assert_payloads();
    }
}

#[test]
fn test_missing_extra_or_corrupt_archives_never_rewrite_others() {
    let fixture = Fixture::new();
    let name = &fixture.names[0];
    let good = fs::read(fixture.sidecar(WINDOWS)).unwrap();
    let assert_rejected = || {
        assert!(assets::normalize(fixture.root(), TAG).is_err());
        assert_eq!(fs::read(fixture.sidecar(WINDOWS)).unwrap(), good);
    };
    fs::remove_file(fixture.sidecar(name)).unwrap();
    assert_rejected();
    fs::remove_file(fixture.root().join(name)).unwrap();
    assert_rejected();
    fs::write(fixture.root().join(name), fixture.payload(name)).unwrap();
    fs::write(fixture.sidecar(name), fixture.canonical(name)).unwrap();
    for extra in ["extra.sha256", "extra.tar.gz", "SHA256SUMS.txt"] {
        let path = fixture.root().join(extra);
        fs::write(&path, "extra").unwrap();
        assert_rejected();
        fs::remove_file(path).unwrap();
    }
    fs::write(fixture.root().join(name), "corrupted").unwrap();
    assert_rejected();
}

#[cfg(unix)]
#[test]
fn test_special_files_and_symlinks_rejected() {
    use std::os::unix::fs::symlink;
    use std::process::Command;
    let fixture = Fixture::new();
    let name = &fixture.names[0];
    let path = fixture.sidecar(name);
    let good = fs::read(fixture.sidecar(WINDOWS)).unwrap();
    fs::remove_file(&path).unwrap();
    symlink(fixture.sidecar(&fixture.names[1]), &path).unwrap();
    assert!(assets::normalize(fixture.root(), TAG).is_err());
    assert!(path.is_symlink());
    fs::remove_file(&path).unwrap();
    fs::write(&path, fixture.canonical(name)).unwrap();
    let archive = fixture.root().join(name);
    fs::remove_file(&archive).unwrap();
    symlink(fixture.root().join(&fixture.names[1]), &archive).unwrap();
    assert!(assets::normalize(fixture.root(), TAG).is_err());
    fs::remove_file(&archive).unwrap();
    fs::write(&archive, fixture.payload(name)).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(
        Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap()
            .success()
    );
    assert!(assets::normalize(fixture.root(), TAG).is_err());
    assert_eq!(fs::read(fixture.sidecar(WINDOWS)).unwrap(), good);
}
