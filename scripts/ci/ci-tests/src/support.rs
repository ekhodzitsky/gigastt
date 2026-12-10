//! Helpers for read-only workflow and mock shell tests.
use regex::Regex;
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Output,
};

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap()
}

pub fn read(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

pub fn workflow(name: &str) -> String {
    read(&format!(".github/workflows/{name}.yml"))
}

pub fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap()
}

pub fn has(source: &str, expected: &str) {
    assert!(source.contains(expected), "missing {expected:?}");
}

pub fn lacks(source: &str, unexpected: &str) {
    assert!(!source.contains(unexpected), "unexpected {unexpected:?}");
}

pub fn has_all(source: &str, expected: &[&str]) {
    for token in expected {
        has(source, token);
    }
}

pub fn block<'a>(source: &'a str, pattern: &str) -> &'a str {
    regex(pattern)
        .captures(source)
        .unwrap_or_else(|| panic!("missing block matching {pattern:?}"))
        .get(1)
        .unwrap()
        .as_str()
}

pub fn named_step<'a>(source: &'a str, name: &str) -> &'a str {
    let content = source
        .split_once(&format!("      - name: {name}\n"))
        .unwrap_or_else(|| panic!("missing step {name}"))
        .1;
    content.split("\n      - ").next().unwrap()
}

pub fn dedent(source: &str) -> String {
    let width = source
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() - line.trim_start().len())
        .min()
        .unwrap_or(0);
    source
        .lines()
        .map(|line| {
            if line.trim().is_empty() {
                ""
            } else {
                &line[width..]
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn executable(path: &Path, contents: &str) {
    fs::write(path, contents).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

pub fn assert_status(output: &Output, expected: i32, case: &str) {
    assert_eq!(
        output.status.code(),
        Some(expected),
        "{case}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

pub fn mock_path(directory: &Path) -> std::ffi::OsString {
    let previous = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(
        std::iter::once(directory.to_owned()).chain(std::env::split_paths(&previous)),
    )
    .unwrap()
}
