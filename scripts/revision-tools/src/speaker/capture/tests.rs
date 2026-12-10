//! Real short child timeout retains partial output without waiting 180 seconds.
use super::*;

#[cfg(unix)]
#[test]
fn test_timeout_preserves_combined_partial_output() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let script = temp.path().join("probe");
    fs::write(
        &script,
        b"#!/bin/sh\nprintf 'stdout'\nprintf 'stderr' >&2\nexec sleep 10\n",
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    let invocation = Invocation {
        binary: &script,
        cwd: temp.path(),
        test: "fixture",
        list: false,
        backend: None,
        merged: true,
    };
    let result = capture_with_timeout(&invocation, Duration::from_secs(1)).unwrap();
    assert!(result.timed_out);
    assert_eq!(result.stdout, b"stdoutstderr");
    assert!(result.check().is_err());
}
