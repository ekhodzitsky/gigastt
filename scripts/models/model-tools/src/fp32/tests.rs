//! Local model installation never publishes invalid or partial files.
use super::*;
use sha2::{Digest, Sha256};

#[test]
fn verified_local_install() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("source");
    let dest = tmp.path().join("installed");
    fs::create_dir(&src).unwrap();
    fs::write(src.join("encoder"), b"model").unwrap();
    let hash = crate::hex(&Sha256::digest(b"model"));
    let pins = [Pin {
        name: "encoder",
        bytes: 5,
        sha256: &hash,
    }];
    assert_eq!(install(&dest, Some(&src), &pins).unwrap(), dest);
    assert_eq!(fs::read(dest.join("encoder")).unwrap(), b"model");
    assert_eq!(
        fs::read_to_string(dest.join("manifest.toml")).unwrap(),
        MANIFEST
    );
}

#[test]
fn failed_install_preserves_existing_and_never_publishes() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("source");
    let dest = tmp.path().join("installed");
    fs::create_dir(&src).unwrap();
    let hash = crate::hex(&Sha256::digest(b"model"));
    let pins = [Pin {
        name: "encoder",
        bytes: 5,
        sha256: &hash,
    }];
    for data in [b"wrong".as_slice(), b"oversized".as_slice()] {
        fs::write(src.join("encoder"), data).unwrap();
        assert!(install(&dest, Some(&src), &pins).is_err());
        assert!(!dest.exists());
    }
    fs::remove_file(src.join("encoder")).unwrap();
    assert!(install(&dest, Some(&src), &pins).is_err());
    fs::create_dir(&dest).unwrap();
    fs::write(dest.join("keep"), b"user").unwrap();
    assert!(install(&dest, Some(&src), &pins).is_err());
    assert_eq!(fs::read(dest.join("keep")).unwrap(), b"user");
}

#[test]
fn download_uses_pinned_revision_and_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let dest = tmp.path().join("installed");
    let hash = crate::hex(&Sha256::digest(b"weights"));
    let pins = [Pin {
        name: "encoder",
        bytes: 7,
        sha256: &hash,
    }];
    install_with(&dest, None, &pins, |url, output, limit| {
        assert!(url.ends_with(&format!("/resolve/{REVISION}/encoder")));
        assert_eq!(limit, 7);
        fs::write(output, b"weights")?;
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read(dest.join("encoder")).unwrap(), b"weights");
}
