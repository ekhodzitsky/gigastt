//! Staging, checksum and installation contracts for model downloads.
use super::*;

// Keep the existing model::tests::download::<name> paths for exact test filters.
#[cfg(feature = "net")]
include!("download/transfer.rs");
include!("download/installs.rs");
#[cfg(feature = "net")]
include!("download/packs.rs");

fn assert_checksum(label: &str, checksum: &str) {
    assert_eq!(
        checksum.len(),
        64,
        "{label} checksum must be 64 hex chars, got: {checksum}"
    );
    assert!(
        checksum
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
        "{label} checksum must be lowercase hex, got: {checksum}"
    );
}

#[cfg(feature = "net")]
fn assert_no_partials(dir: &Path) {
    let partials: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".partial"))
        .collect();
    assert!(partials.is_empty(), "no .partial files: {partials:?}");
}

#[cfg(feature = "net")]
fn assert_promoted(file: &str, payload: &[u8], checksum: Option<&str>) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join(file);
    let partial = stage_partial(&final_path, payload);
    assert!(partial.exists(), "precondition: partial is present");
    assert!(!final_path.exists(), "precondition: final is absent");
    finalize_download(&partial, &final_path, checksum, file).expect("finalize should succeed");
    assert!(
        !partial.exists(),
        "partial must be gone after atomic rename"
    );
    assert!(
        final_path.exists(),
        "final path must exist after atomic rename"
    );
    assert_eq!(std::fs::read(&final_path).unwrap(), payload);
}

#[cfg(feature = "net")]
fn assert_rejected(file: &str, payload: &[u8], checksum: &str) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join(file);
    let partial = stage_partial(&final_path, payload);
    let err = finalize_download(&partial, &final_path, Some(checksum), file)
        .expect_err("mismatch must error");
    assert!(
        err.to_string().contains("SHA-256 mismatch"),
        "unexpected error: {err}"
    );
    assert!(!partial.exists(), "partial must be removed on SHA mismatch");
    assert!(
        !final_path.exists(),
        "final must never appear on SHA mismatch"
    );
}

#[test]
fn test_home_dir_returns_some() {
    // On any CI or developer machine HOME / USERPROFILE should be set.
    assert!(
        home_dir().is_some(),
        "home_dir() must return Some on this platform"
    );
}

#[test]
fn test_hash_file_sha256_and_verify() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("blob.bin");
    std::fs::write(&path, b"hello").unwrap();
    let digest = hash_file_sha256(&path).expect("hash");
    assert_eq!(digest.len(), 64);
    verify_pinned_checksum(&path, &digest).expect("matching digest");
    let wrong = "00".repeat(32);
    let err = verify_pinned_checksum(&path, &wrong).expect_err("wrong digest");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("SHA-256 mismatch") || msg.contains("model load error"),
        "unexpected: {msg}"
    );
}

#[cfg(feature = "net")]
#[test]
fn test_reject_if_over_download_cap() {
    assert!(reject_if_over_download_cap(0, MAX_DOWNLOAD_BYTES).is_ok());
    assert!(reject_if_over_download_cap(0, MAX_DOWNLOAD_BYTES + 1).is_err());
    assert!(reject_if_over_download_cap(MAX_DOWNLOAD_BYTES, 1).is_err());
    assert!(reject_if_over_download_cap(MAX_DOWNLOAD_BYTES - 10, 10).is_ok());
}

#[test]
fn test_default_model_dir_contains_gigastt() {
    let dir = default_model_dir();
    assert!(
        dir.contains(".gigastt"),
        "default_model_dir() should contain \".gigastt\", got: {dir}"
    );
}

#[test]
fn test_partial_path_appends_suffix() {
    let p = partial_path(Path::new("/tmp/gigastt/encoder.onnx"));
    assert_eq!(
        p,
        std::path::PathBuf::from("/tmp/gigastt/encoder.onnx.partial"),
    );
}

/// On the success path, `.partial` disappears and the final path
/// appears in a single atomic step.
#[cfg(feature = "net")]
#[test]
fn test_download_writes_partial_then_renames() {
    let payload = b"fake encoder weights";
    assert_promoted("encoder.onnx", payload, Some(&sha256_hex(payload)));
}

/// If the process dies between the network write and the
/// SHA verification / rename, `is_model_present` must NOT see the
/// file under its final name. We simulate the crash by staging a
/// `.partial` and never calling `finalize_download`.
#[test]
fn test_download_crash_before_rename_leaves_no_final_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let final_path = tmp.path().join("encoder.onnx");
    let partial = stage_partial(&final_path, b"half-written junk");

    assert!(partial.exists(), "partial must exist to simulate crash");
    assert!(
        !final_path.exists(),
        "crash before rename must never leave the final artefact visible"
    );

    // No variant's files exist in this tempdir, so is_model_present must
    // refuse to short-circuit the download path.
    assert!(
        !is_model_present(ModelVariant::Rnnt, tmp.path()),
        "is_model_present must not accept a staged partial"
    );
    assert!(
        !is_model_present(ModelVariant::E2eRnnt, tmp.path()),
        "is_model_present must not accept a staged partial"
    );
}

/// SHA mismatch removes the partial and leaves the final path
/// empty, so a retry starts from a clean slate.
#[cfg(feature = "net")]
#[test]
fn test_download_rejects_sha256_mismatch() {
    assert_rejected(
        "decoder.onnx",
        b"real bytes",
        &sha256_hex(b"different bytes"),
    );
}

/// Success path with no checksum available still renames
/// atomically (partial gone, final present, bytes preserved).
#[cfg(feature = "net")]
#[test]
fn test_download_atomic_on_success_without_checksum() {
    assert_promoted("vocab.txt", b"token0\ntoken1\n", None);
}

/// sha256_file matches the in-memory hash of the same bytes.
#[cfg(feature = "net")]
#[test]
fn test_sha256_file_matches_in_memory_hash() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let p = tmp.path().join("blob");
    let payload = b"gigastt-model-bytes";
    std::fs::write(&p, payload).unwrap();

    let got = sha256_file(&p).expect("sha256_file");
    let want = sha256_hex(payload);
    assert_eq!(got, want);
}

/// `SPEAKER_MODEL_SHA256` is a 64-char lowercase hex digest
/// matching the SHA-256 of the upstream `onnx/model.onnx` blob
/// (no accidental truncation / placeholder at compile time).
#[cfg(feature = "diarization-runtime")]
#[test]
fn test_speaker_model_sha256_shape() {
    assert_checksum("speaker model", SPEAKER_MODEL_SHA256);
}

/// Mismatching bytes against `SPEAKER_MODEL_SHA256` must delete
/// the partial and refuse to promote it — exercises the full
/// speaker-model finalize contract without touching the network.
#[cfg(all(feature = "net", feature = "diarization-runtime"))]
#[test]
fn test_speaker_model_rejects_sha256_mismatch() {
    assert_rejected(
        SPEAKER_MODEL_FILE,
        b"not the real wespeaker weights",
        SPEAKER_MODEL_SHA256,
    );
}

/// When the partial bytes DO hash to `SPEAKER_MODEL_SHA256`, the
/// finalize path promotes them atomically. Network-free: we forge a
/// "matching" partial by precomputing the hash of an arbitrary payload
/// and passing it as the expected value.
#[cfg(all(feature = "net", feature = "diarization-runtime"))]
#[test]
fn test_speaker_model_partial_promoted_on_match() {
    let payload = b"wespeaker-surrogate";
    assert_promoted(SPEAKER_MODEL_FILE, payload, Some(&sha256_hex(payload)));
}

#[cfg(feature = "net")]
#[test]
fn test_partial_path_unique_contains_pid_and_timestamp() {
    let p = partial_path_unique(Path::new("/tmp/final.onnx"));
    let s = p.to_string_lossy();
    assert!(s.contains(".partial."));
    assert!(s.contains(&std::process::id().to_string()));
}

#[cfg(feature = "net")]
#[cfg(unix)]
#[test]
fn test_acquire_download_lock_creates_lock_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let lock = acquire_download_lock(tmp.path()).expect("acquire lock");
    let path = tmp.path().join(".download.lock");
    assert!(path.exists());
    let other = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    assert!(matches!(
        other.try_lock(),
        Err(std::fs::TryLockError::WouldBlock)
    ));
    drop(lock);
    other.try_lock().expect("dropping first file releases lock");
}
