//! Process-local environment for CLI tests. Never mutate the test runner's environment.

use std::{env, ffi::OsStr, process::Command};

const CHILD_CASE: &str = "GIGASTT_TEST_CLI_ENV_CASE";
const COMPLETED: &str = "gigastt CLI environment case completed: ";

type EnvCase<'a> = (&'a [(&'a str, Option<&'a str>)], fn());

/// Run each case in the same test executable with its own immutable environment.
/// The child runs the original assertions, not a duplicate CLI implementation.
pub(super) fn run_env_cases(module: &str, name: &str, cases: &[EnvCase<'_>]) {
    // module_path! includes the crate name; libtest's exact name does not.
    let (_, module) = module.split_once("::").expect("test module path");
    let fullname = format!("{module}::{name}");
    assert!(
        !cases.is_empty(),
        "missing environment cases for {fullname}"
    );

    if let Some(marker) = env::var_os(CHILD_CASE) {
        let marker = marker.to_str().expect("non-UTF-8 child case marker");
        let (test, index) = marker.rsplit_once('#').expect("invalid child case marker");
        assert_eq!(test, fullname, "unexpected child test");
        let index = index.parse::<usize>().expect("invalid child case index");
        assert_eq!(
            marker,
            format!("{fullname}#{index}"),
            "invalid child case marker"
        );
        let (overrides, run) = cases.get(index).expect("unknown child case index");
        for (key, value) in *overrides {
            assert_eq!(
                env::var_os(key).as_deref(),
                value.map(OsStr::new),
                "unexpected child environment: {key}"
            );
        }
        run();
        // Emit only after every assertion in the selected case ran. The leading
        // newline separates this line from libtest's uncaptured test prefix.
        println!("\n{COMPLETED}{marker}");
        return;
    }

    let executable = env::current_exe().expect("locate current test executable");
    for (index, (overrides, _)) in cases.iter().enumerate() {
        let marker = format!("{fullname}#{index}");
        let mut command = Command::new(&executable);
        command
            .args(["--exact", &fullname, "--nocapture"])
            .env(CHILD_CASE, &marker);
        let parent_values: Vec<_> = overrides.iter().map(|(key, _)| env::var_os(key)).collect();
        for (key, value) in *overrides {
            assert_ne!(*key, CHILD_CASE, "reserved child case variable");
            match value {
                Some(value) => {
                    command.env(key, value);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }
        let output = command.output().expect("run isolated CLI test case");
        for ((key, _), parent_value) in overrides.iter().zip(parent_values) {
            assert_eq!(
                env::var_os(key),
                parent_value,
                "parent environment changed: {key}"
            );
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let completed = format!("{COMPLETED}{marker}");
        assert!(
            output.status.success() && stdout.lines().any(|line| line == completed),
            "isolated case {marker} failed or did not run ({}):\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

macro_rules! isolated_env_test {
    ($name:ident, $($overrides:expr => $body:block),+ $(,)?) => {
        #[test]
        fn $name() {
            $crate::test_env::run_env_cases(
                module_path!(),
                stringify!($name),
                &[$((&$overrides, || $body)),+],
            );
        }
    };
}
pub(super) use isolated_env_test;

#[cfg(test)]
mod tests {
    use super::{CHILD_CASE, COMPLETED};

    isolated_env_test!(test_child_env_override_and_removal,
        [("GIGASTT_TEST_ENV_ISOLATION", Some("child"))] => {
            assert_eq!(std::env::var("GIGASTT_TEST_ENV_ISOLATION").as_deref(), Ok("child"));
        },
        [("GIGASTT_TEST_ENV_ISOLATION", None)] => {
            assert!(std::env::var_os("GIGASTT_TEST_ENV_ISOLATION").is_none());
        },
    );

    #[test]
    fn test_invalid_child_case_cannot_pass() {
        const TEST: &str = "test_env::tests::test_child_env_override_and_removal";
        let exe = std::env::current_exe().unwrap();
        for (marker, reason) in [
            ("malformed".to_owned(), "invalid child case marker"),
            ("wrong_test#0".to_owned(), "unexpected child test"),
            (format!("{TEST}#999"), "unknown child case index"),
            (format!("{TEST}#00"), "invalid child case marker"),
            // Correct case identity, but its required environment is missing.
            (format!("{TEST}#0"), "unexpected child environment"),
        ] {
            let output = std::process::Command::new(&exe)
                .args(["--exact", TEST, "--nocapture"])
                .env(CHILD_CASE, &marker)
                .env_remove("GIGASTT_TEST_ENV_ISOLATION")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("running 1 test"));
            assert!(!output.status.success(), "unexpected success for {marker}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(reason),
                "wrong failure for {marker}"
            );
            assert!(
                !stdout.contains(COMPLETED),
                "unexecuted case reported completion"
            );
        }
    }
}
