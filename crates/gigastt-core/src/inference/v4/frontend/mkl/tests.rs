use super::profile::{PROFILE, Pin, Profile, verify_file};
use super::*;
use crate::sha256::{Sha256, hex_lower};

#[test]
fn test_mkl_artifact_hash_size_and_regular_file_are_required() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.so");
    let mut h = Sha256::new();
    h.update(b"trusted");
    let pin = Pin {
        file: "test.so".into(),
        bytes: 7,
        sha256: hex_lower(&h.finalize()),
    };
    assert!(verify_file(dir.path(), &pin).is_err());
    std::fs::write(&path, b"trusted").unwrap();
    assert!(verify_file(dir.path(), &pin).is_ok());
    std::fs::write(&path, b"trusteD").unwrap();
    assert!(verify_file(dir.path(), &pin).is_err());
    std::fs::write(&path, b"short").unwrap();
    assert!(verify_file(dir.path(), &pin).is_err());
    std::fs::remove_file(&path).unwrap();
    let other = dir.path().join("other");
    std::fs::write(&other, b"trusted").unwrap();
    std::os::unix::fs::symlink(other, path).unwrap();
    assert!(verify_file(dir.path(), &pin).is_err());
}

#[test]
fn test_mkl_wrong_abi_and_runtime_version_are_rejected() {
    let profile: Profile = serde_json::from_str(PROFILE).unwrap();
    assert!(check_abi(profile.shim_abi, profile.shim_abi).is_ok());
    assert!(check_abi(profile.shim_abi + 1, profile.shim_abi).is_err());
    assert!(check_version(&profile.version, &profile.version).is_ok());
    assert!(check_version("2025.0", &profile.version).is_err());
}

#[test]
fn test_mkl_status_c_layout_and_missing_symbol() {
    assert_eq!(std::mem::size_of::<MklStatus>(), 40);
    check_missing_symbol();
}

#[test]
fn test_mkl_namespace_rejects_unknown_paths_without_loading() {
    let expected = BTreeSet::from([PathBuf::from("/not-a-real-library")]);
    assert!(verify_namespace_paths(&[], &expected).is_err());
    assert!(verify_namespace_paths(&[PathBuf::from("relative.so")], &expected).is_err());
}
#[test]
fn test_mkl_failed_attempt_cannot_reload_another_directory() {
    let attempt = RuntimeAttempt::failed(PathBuf::from("/first"), "fake load failure".into());
    assert!(
        attempt
            .get_for(Path::new("/first"))
            .err()
            .unwrap()
            .to_string()
            .contains("restart required")
    );
    assert!(
        attempt
            .get_for(Path::new("/other"))
            .err()
            .unwrap()
            .to_string()
            .contains("different")
    );
}
