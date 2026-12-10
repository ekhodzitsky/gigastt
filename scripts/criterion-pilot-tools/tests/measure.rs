//! Actual subprocess fixture verifies exact Criterion arguments and merged raw process log.

#[cfg(unix)]
#[test]
fn test_exact_command_environment_and_raw_logs() {
    use gigastt_criterion_pilot_tools::{Artifact, binary_hash, measure};
    use std::{fs, os::unix::fs::PermissionsExt};
    let temp = tempfile::tempdir().unwrap();
    let binary = temp.path().join("fixture");
    fs::write(&binary,r#"#!/bin/sh
set -eu
test "$*" = "--bench --noplot --save-baseline main --exact --sample-size 10 --warm-up-time 1 --measurement-time 1 case"
mkdir -p "$CRITERION_HOME/case/main"
printf '%s' '{"iters":[1,1,1,1,1,1,1,1,1,1],"times":[3,3,3,3,3,3,3,3,3,3]}' > "$CRITERION_HOME/case/main/sample.json"
printf '%s' '{"mean":{"point_estimate":3}}' > "$CRITERION_HOME/case/main/estimates.json"
echo 'stdout fixture'
echo 'stderr fixture' >&2
"#).unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let artifact = Artifact {
        sha256: binary_hash(&binary).unwrap(),
        path: binary,
    };
    let home = temp.path().join("pilot/home");
    let result = measure(&artifact, "case", &home, temp.path()).unwrap();
    assert_eq!(result["mean_ns"], 3);
    assert_eq!(result["binary_sha256"], artifact.sha256);
    assert_eq!(
        fs::read_to_string(home.join("process.log")).unwrap(),
        "stdout fixture\nstderr fixture\n"
    );
    assert!(
        result["finished_epoch"].as_f64().unwrap() >= result["started_epoch"].as_f64().unwrap()
    );
}
