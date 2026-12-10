//! Release archive and binary checks without actual model assets.

use flate2::{Compression, write::GzEncoder};
use gigastt_check_tools::release;
use std::{fs, fs::File, path::PathBuf};
use tar::{Builder, Header};
use tempfile::TempDir;

const NOTICE: &[u8] = b"test coefficient license";
const FAKE: &[u8] = br#"#!/bin/sh
case "$*" in
  --version) echo 'gigastt 2.24.0'; exit 0;;
  *--pack*gigaam-v4-rnnt*) echo 'Offline mode requires --archive FILE' >&2;;
  *--pack*gigaam-v4-ctc*) echo 'Offline mode requires --pack-index FILE' >&2;;
  *download*) echo 'offline mode v3_rnnt_encoder_int8.onnx' >&2;;
  *--model-precision*int8*) echo 'requires fp32' >&2;;
  *--model-precision*fp32*) echo 'model load error at missing' >&2;;
esac
exit 1
"#;

struct Fixture {
    _temp: TempDir,
    archive: PathBuf,
    license: PathBuf,
    extract: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let archive = temp.path().join("release.tar.gz");
        let license = temp.path().join("license");
        let extract = temp.path().join("extract");
        fs::write(&license, NOTICE).unwrap();
        fs::create_dir(&extract).unwrap();
        Self {
            _temp: temp,
            archive,
            license,
            extract,
        }
    }

    fn pack(&self, files: &[(&str, &[u8])]) {
        let encoder = GzEncoder::new(File::create(&self.archive).unwrap(), Compression::default());
        let mut tar = Builder::new(encoder);
        for (name, content) in files {
            let mut header = Header::new_gnu();
            header.set_size(content.len() as u64);
            header.set_mode(0o700);
            header.set_cksum();
            tar.append_data(&mut header, name, *content).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
    }

    fn extract(&self) -> anyhow::Result<PathBuf> {
        release::extract_binary(&self.archive, &self.extract, &self.license)
    }
}

#[test]
fn test_exact_required_archive_members() {
    let f = Fixture::new();
    f.pack(&[
        ("gigastt", FAKE),
        ("LICENSE-GigaAM-frontend", NOTICE),
        ("unrelated", b"ignored"),
    ]);
    let binary = f.extract().unwrap();
    assert_eq!(fs::read(binary).unwrap(), FAKE);
    assert!(!f.extract.join("unrelated").exists());
}

#[test]
fn test_missing_duplicate_wrong_notice_and_empty_binary_fail() {
    for files in [
        vec![("gigastt", FAKE)],
        vec![
            ("gigastt", FAKE),
            ("gigastt", FAKE),
            ("LICENSE-GigaAM-frontend", NOTICE),
        ],
        vec![("gigastt", FAKE), ("LICENSE-GigaAM-frontend", b"wrong")],
        vec![("gigastt", b""), ("LICENSE-GigaAM-frontend", NOTICE)],
    ] {
        let f = Fixture::new();
        f.pack(&files);
        assert!(f.extract().is_err());
    }
}

#[cfg(unix)]
#[test]
fn test_exact_binary_cli_model_free_validation() {
    let f = Fixture::new();
    f.pack(&[("gigastt", FAKE), ("LICENSE-GigaAM-frontend", NOTICE)]);
    let binary = f.extract().unwrap();
    let work = tempfile::tempdir().unwrap();
    release::check_binary(&binary, "2.24.0", work.path()).unwrap();
    let work = tempfile::tempdir().unwrap();
    assert!(release::check_binary(&binary, "2.23.0", work.path()).is_err());
}

#[test]
fn test_executable_target_is_regular_and_not_replaced() {
    let f = Fixture::new();
    f.pack(&[("gigastt", FAKE), ("LICENSE-GigaAM-frontend", NOTICE)]);
    let existing = f.extract.join("gigastt");
    fs::write(&existing, b"untouched").unwrap();
    assert!(f.extract().is_err());
    assert_eq!(fs::read(existing).unwrap(), b"untouched");
}
