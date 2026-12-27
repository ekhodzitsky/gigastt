//! Real short child timeout retains partial output without waiting 180 seconds.
use super::*;

#[cfg(unix)]
#[test]
fn test_timeout_preserves_combined_partial_output() {
    let temp = tempfile::tempdir().unwrap();
    // Executing a newly created file can delay the first write past the timeout.
    std::fs::write(
        temp.path().join("probe"),
        b"printf 'stdout'\nprintf 'stderr' >&2\nexec sleep 10\n",
    )
    .unwrap();
    let invocation = Invocation {
        binary: Path::new("/bin/sh"),
        cwd: temp.path(),
        test: "probe",
        list: false,
        backend: None,
        merged: true,
    };
    let result = capture_with_timeout(&invocation, Duration::from_secs(1)).unwrap();
    assert!(result.timed_out);
    assert_eq!(result.stdout, b"stdoutstderr");
    assert!(result.check().is_err());
}
