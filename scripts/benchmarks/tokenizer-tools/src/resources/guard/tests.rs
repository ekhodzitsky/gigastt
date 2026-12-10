//! Nonzero partial du output is never treated as a successful measurement.
use super::*;

fn bad() -> Du {
    Du {
        code: 1,
        stdout: "1 partial\n".into(),
        stderr: "race".into(),
    }
}

#[test]
fn test_partial_du_retries_and_fails_closed() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().canonicalize().unwrap();
    let mut guard = ResourceGuard::new(path.clone(), [path.clone(), path.clone()]);
    let mut attempts = 0;
    let size = guard
        .size_with(&path, &mut |_| {
            attempts += 1;
            if attempts == 1 {
                Ok(bad())
            } else {
                Ok(Du {
                    code: 0,
                    stdout: "456 target\n".into(),
                    stderr: String::new(),
                })
            }
        })
        .unwrap();
    assert_eq!(size, 456);
    assert_eq!(attempts, 2);
    assert!(guard.size_with(&path, &mut |_| Ok(bad())).is_err());
    assert_eq!(guard.samples.len(), 4);
}
