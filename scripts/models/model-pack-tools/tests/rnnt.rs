//! Legacy byte identity and bounded RNNT archive/installer regressions.

use flate2::{Compression, GzBuilder};
use gigastt_model_pack_tools::{
    archive::{Member, Members, Sources, unpack_archive, write_archive},
    cli::installer_root,
    digest::{Payload, archive_digest, digest},
    filesystem::{
        PreparedDestination, Signature, Verification, ensure_verifier, publish_noreplace,
        regular_reader,
    },
    rnnt::{CATALOGUE_NAME, install_archive, qualified_plan},
};
use std::{
    fs,
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

fn members() -> Members {
    let elements: [(&str, &[u8]); 3] = [
        ("file/encoder.onnx", b"tiny encoder"),
        ("native/step.onnx", b"tiny step"),
        ("LICENSE-GigaAM", b"fixture license\n"),
    ];
    elements
        .into_iter()
        .map(|(name, bytes)| {
            (
                name.to_owned(),
                Member {
                    destination: name.to_owned(),
                    payload: Payload::bytes(bytes.to_vec()),
                },
            )
        })
        .collect()
}

fn packed(members: &Members) -> Vec<u8> {
    let mut buffer = Vec::new();
    write_archive(&mut buffer, members, &Sources::new()).unwrap();
    buffer
}

fn install(
    path: &Path,
    hash: &str,
    destination: &Path,
    members: &Members,
) -> anyhow::Result<PathBuf> {
    install_archive(
        path,
        destination,
        members,
        &Verification {
            sha256: hash,
            signature: None,
        },
    )
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(Vec::new(), Compression::fast());
    gzip.write_all(bytes).unwrap();
    gzip.finish().unwrap()
}

fn raw_archive(bytes: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_end(&mut raw)
        .unwrap();
    raw
}

#[test]
fn test_qualified_plan_matches_legacy_manifest_bytes() {
    let plan = qualified_plan(&installer_root().join(CATALOGUE_NAME)).unwrap();
    assert_eq!(plan.members.len(), 23);
    for (name, size, sha256) in [
        (
            "LICENSE-GigaAM",
            1061,
            "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
        ),
        (
            "PROVENANCE.json",
            6269,
            "4cff5aa225613971b0c814b1c59d3d91ab2b3f936fe59a59afbb058fd902cdc7",
        ),
        (
            "file/manifest.toml",
            1556,
            "eb265daeefeddd57cd5b2ce07e5898135ff8172dcc217edea0cd179911d3e5b5",
        ),
        (
            "native/manifest.toml",
            2366,
            "04a55bbac38de0f528127360201b0c645580e1f5eb88befcf17513a04cefbda3",
        ),
        (
            "SHA256SUMS",
            2129,
            "26f12c39b657ccafbf37f0d6fc025d319fca489a06dc6bc2dd8edf73370c5c38",
        ),
    ] {
        assert_eq!(plan.members[name].payload.size, size);
        assert_eq!(plan.members[name].payload.sha256, sha256, "{name}");
    }
}

#[test]
fn test_canonical_archive_matches_legacy_compressed_bytes_and_installs() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let bytes = packed(&members);
    assert_eq!(bytes.len(), 251);
    let hash = digest(&bytes);
    assert_eq!(
        hash,
        "598497427fd9a9387f19f01e952b607a052eaeb0f11901801595d6ae961c80a2"
    );
    assert_eq!(bytes, packed(&members));
    let archive = temp.path().join("archive.tar.gz");
    fs::write(&archive, bytes).unwrap();
    let destination = temp.path().join("installed");
    install(&archive, &hash, &destination, &members).unwrap();
    for member in members.values() {
        assert_eq!(
            fs::read(destination.join(&member.destination)).unwrap(),
            member.payload.data.as_ref().unwrap().as_slice()
        );
    }
    assert!(install(&archive, &hash, &destination, &members).is_err());
}

#[test]
fn test_changed_payload_and_noncanonical_archive_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let bytes = packed(&members);
    let raw = raw_archive(&bytes);
    let mut damaged = raw.clone();
    let offset = damaged
        .windows(b"tiny encoder".len())
        .position(|chunk| chunk == b"tiny encoder")
        .unwrap();
    damaged[offset] = b'X';
    let mut noncanonical = raw.clone();
    noncanonical[100] = b'1';
    let archive = temp.path().join("archive");
    let destination = temp.path().join("installed");
    for altered in [
        gzip(&damaged),
        gzip(&noncanonical),
        gzip(&raw[..660]),
        gzip(&[raw.as_slice(), b"trailing"].concat()),
    ] {
        fs::write(&archive, &altered).unwrap();
        assert!(install(&archive, &digest(&altered), &destination, &members).is_err());
        assert!(!destination.exists());
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
    }
}

#[test]
fn test_trailing_compressed_bytes_and_bad_outer_digest_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let bytes = packed(&members);
    let archive = temp.path().join("archive");
    let destination = temp.path().join("installed");
    fs::write(&archive, &bytes).unwrap();
    assert!(install(&archive, &"0".repeat(64), &destination, &members).is_err());
    for trailing in [gzip(b""), vec![0; 512]] {
        let mut altered = bytes.clone();
        altered.extend(trailing);
        fs::write(&archive, &altered).unwrap();
        let error = install(&archive, &digest(&altered), &destination, &members).unwrap_err();
        assert!(format!("{error:#}").contains("trailing compressed bytes"));
        assert!(!destination.exists());
    }
}

#[test]
fn test_compressed_digest_is_rechecked_from_same_stream() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let mut bytes = packed(&members);
    let old = archive_digest(&mut Cursor::new(&bytes)).unwrap();
    bytes[4] ^= 1;
    let staged = PreparedDestination::new(&temp.path().join("installed")).unwrap();
    let new = unpack_archive(&bytes[..], staged.staging(), &members).unwrap();
    assert_ne!(old, new);
    assert_eq!(new, digest(&bytes));
}

#[test]
fn test_no_replace_and_nonregular_inputs() {
    let temp = tempfile::tempdir().unwrap();
    let staged = temp.path().join("ready");
    let destination = temp.path().join("installed");
    fs::create_dir(&staged).unwrap();
    fs::create_dir(&destination).unwrap();
    assert!(publish_noreplace(&staged, &destination).is_err());
    assert!(staged.is_dir() && destination.is_dir());
    fs::remove_dir(&destination).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(temp.path().join("absent"), &destination).unwrap();
        assert!(PreparedDestination::new(&destination).is_err());
        assert!(regular_reader(&destination).is_err());
    }
    assert!(regular_reader(&staged).is_err());
    let fifo = temp.path().join("input-fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    assert!(regular_reader(&fifo).is_err());
}

#[test]
fn test_signature_failure_leaves_no_destination() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let bytes = packed(&members);
    let archive = temp.path().join("archive");
    fs::write(&archive, &bytes).unwrap();
    let signature = Signature {
        signature: temp.path().join("missing.sig"),
        public_key: temp.path().join("missing.pub"),
    };
    let destination = temp.path().join("installed");
    assert!(
        install_archive(
            &archive,
            &destination,
            &members,
            &Verification {
                sha256: &digest(&bytes),
                signature: Some(&signature)
            }
        )
        .is_err()
    );
    assert!(!destination.exists());
}

#[test]
#[ignore = "requires local minisign executable"]
fn test_real_minisign_verifies_open_archive() {
    let temp = tempfile::tempdir().unwrap();
    let members = members();
    let bytes = packed(&members);
    let archive = temp.path().join("archive");
    fs::write(&archive, &bytes).unwrap();
    let pair = Signature {
        signature: temp.path().join("archive.sig"),
        public_key: temp.path().join("key.pub"),
    };
    ensure_verifier(Some(&pair)).unwrap();
    sign_fixture(temp.path(), &archive, &pair);
    let destination = temp.path().join("installed");
    install_archive(
        &archive,
        &destination,
        &members,
        &Verification {
            sha256: &digest(&bytes),
            signature: Some(&pair),
        },
    )
    .unwrap();
    assert!(destination.is_dir());
}

fn sign_fixture(directory: &Path, archive: &Path, pair: &Signature) {
    let secret = directory.join("key.sec");
    assert!(
        Command::new("minisign")
            .args(["-G", "-W", "-p"])
            .arg(&pair.public_key)
            .arg("-s")
            .arg(&secret)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("minisign")
            .args(["-S", "-s"])
            .arg(&secret)
            .arg("-m")
            .arg(archive)
            .arg("-x")
            .arg(&pair.signature)
            .status()
            .unwrap()
            .success()
    );
}
