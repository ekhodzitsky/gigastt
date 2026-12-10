//! Execute the real smoke-check shell snippet against a controlled fake CLI.
use crate::support::{assert_status, dedent, executable, workflow};
use std::{fs, process::Command};

#[test]
fn test_coreml_smoke_rejects_cpu_fallback_from_either_stream() {
    let ci = workflow("ci");
    let step = ci
        .split_once("      - name: CoreML runtime smoke\n")
        .unwrap()
        .1;
    let snippet = dedent(
        step.split_once("        run: |\n")
            .unwrap()
            .1
            .split_once("\n  build-cuda:")
            .unwrap()
            .0,
    );
    let fallback = "CoreML EP failed at runtime; falling back to CPU execution provider";
    let fallback_stdout = format!("{fallback}\n60000 тенге");
    for (case, stdout, stderr, code, expected) in [
        ("expected transcript", "60000 тенге", "", "0", 0),
        ("fallback in stdout", fallback_stdout.as_str(), "", "0", 1),
        ("fallback in stderr", "60000 тенге", fallback, "0", 1),
        ("missing reference text", "other words", "", "0", 1),
        ("recognition error", "60000 тенге", "", "7", 7),
    ] {
        run_case(&snippet, (case, stdout, stderr, code, expected));
    }
}

fn run_case(snippet: &str, case: (&str, &str, &str, &str, i32)) {
    let (case, stdout, stderr, code, expected) = case;
    let directory = tempfile::tempdir().unwrap();
    let binary = directory.path().join("target/release/gigastt");
    fs::create_dir_all(binary.parent().unwrap()).unwrap();
    executable(
        &binary,
        "#!/bin/sh\nprintf \"%s\\n\" \"$SMOKE_STDOUT\"\nprintf \"%s\\n\" \"$SMOKE_STDERR\" >&2\nexit \"$SMOKE_STATUS\"\n",
    );
    let result = Command::new("bash")
        .args(["-eo", "pipefail", "-c", snippet])
        .current_dir(directory.path())
        .env("SMOKE_STDOUT", stdout)
        .env("SMOKE_STDERR", stderr)
        .env("SMOKE_STATUS", code)
        .output()
        .unwrap();
    assert_status(&result, expected, case);
}
