//! Exact candidate test invocation, output and hash guards.
use super::*;
use std::{fs, path::PathBuf};

struct Fixture {
    _temp: tempfile::TempDir,
    root: PathBuf,
    probe: Probe,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let path = root.join("candidate-probe");
        fs::write(&path, b"candidate").unwrap();
        let probe = Probe {
            sha256: sha(&path).unwrap(),
            path,
        };
        Self {
            _temp: temp,
            root,
            probe,
        }
    }

    fn checks(
        &self,
        run: &mut impl FnMut(&Invocation<'_>) -> Result<Captured>,
    ) -> Result<Vec<Value>> {
        candidate_checks_with(&self.root, &self.probe, run)
    }
}

fn captured(text: &str, status: i32) -> Captured {
    Captured {
        stdout: text.as_bytes().to_vec(),
        stderr: Vec::new(),
        status: Some(status),
        timed_out: false,
    }
}

fn successful(invocation: &Invocation<'_>) -> Captured {
    let test = invocation.test;
    let text = if invocation.list {
        format!("{test}: test\n\n1 test, 0 benchmarks\n")
    } else {
        format!(
            "running 1 test\ntest {test} ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out"
        )
    };
    captured(&text, 0)
}

#[test]
fn test_exact_three_candidate_checks_and_log_receipts() {
    let fixture = Fixture::new();
    let mut executions = Vec::new();
    let records = fixture
        .checks(&mut |invocation| {
            assert_eq!(invocation.cwd, fixture.root);
            assert!(invocation.merged);
            if !invocation.list {
                assert_eq!(
                    invocation.args()[1..],
                    ["--ignored", "--exact", "--test-threads=1", "--nocapture"]
                );
                executions.push((
                    invocation.test.to_owned(),
                    invocation.backend.map(str::to_owned),
                ));
            }
            Ok(successful(invocation))
        })
        .unwrap();
    assert_eq!(
        executions,
        [
            (ORACLE.into(), None),
            (RESOURCE.into(), Some("production".into())),
            (RESOURCE.into(), Some("legacy-tract".into()))
        ]
    );
    assert_eq!(records.len(), 3);
    for (record, log) in records.iter().zip([
        "speaker-performance.log",
        "speaker-resources-production.log",
        "speaker-resources-legacy-tract.log",
    ]) {
        assert_eq!(record["binary_sha256"], fixture.probe.sha256);
        assert_eq!(record["log_sha256"], sha(&fixture.root.join(log)).unwrap());
    }
}

#[test]
fn test_missing_listing_and_zero_test_completion_fail_closed() {
    let fixture = Fixture::new();
    for response in [
        "0 tests, 0 benchmarks",
        "wrong: test\n1 test, 0 benchmarks",
        "wrong: test\nwrong: test\n2 tests, 0 benchmarks",
    ] {
        let mut calls = 0;
        assert!(
            fixture
                .checks(&mut |_| {
                    calls += 1;
                    Ok(captured(response, 0))
                })
                .is_err()
        );
        assert_eq!(calls, 1);
    }
    let mut calls = 0;
    let result = fixture.checks(&mut |invocation| {
        calls += 1;
        if invocation.list {
            Ok(successful(invocation))
        } else {
            Ok(captured("test result: ok. 0 passed", 0))
        }
    });
    assert!(result.is_err());
    assert_eq!(calls, 2);
}

#[test]
fn test_failed_or_timed_out_test_retains_partial_log_and_stops() {
    let fixture = Fixture::new();
    for timeout in [false, true] {
        let mut calls = 0;
        let result = fixture.checks(&mut |invocation| {
            calls += 1;
            if invocation.list {
                return Ok(successful(invocation));
            }
            let mut failure = captured("failed candidate test", 1);
            failure.timed_out = timeout;
            Ok(failure)
        });
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(
            fs::read(fixture.root.join("speaker-performance.log")).unwrap(),
            b"failed candidate test"
        );
    }
}

#[test]
fn test_binary_mutation_rejected_before_run_and_after_listing() {
    let fixture = Fixture::new();
    fs::write(&fixture.probe.path, b"wrong executable").unwrap();
    assert!(
        fixture
            .checks(&mut |_| panic!("must not invoke mutated binary"))
            .is_err()
    );
    fs::write(&fixture.probe.path, b"candidate").unwrap();
    let mut calls = 0;
    assert!(
        fixture
            .checks(&mut |invocation| {
                calls += 1;
                fs::write(&fixture.probe.path, b"changed after listing")?;
                Ok(successful(invocation))
            })
            .is_err()
    );
    assert_eq!(calls, 1);
}

#[test]
fn test_unexpected_environment_overrides_rejected() {
    reject_overrides(|_| false).unwrap();
    for name in FORBIDDEN {
        assert!(reject_overrides(|key| key == name).is_err());
    }
}
