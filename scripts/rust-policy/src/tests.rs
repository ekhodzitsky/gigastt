//! Regression coverage for architecture checks.
use super::*;

#[test]
fn detects_long_functions_and_arguments() {
    let source = format!("fn f(a:u8,b:u8,c:u8,d:u8,e:u8) {{\n{}\n}}", "\n".repeat(41));
    let findings = scan_rust("crates/a/src/lib.rs", &source);
    assert_eq!(findings.len(), 2);
}

#[test]
fn rejects_inline_tests_but_accepts_separate_files() {
    let source = "#[cfg(test)] mod tests { #[tokio::test] async fn x() {} }";
    assert_eq!(scan_rust("crates/a/src/lib.rs", source).len(), 2);
    assert!(scan_rust("crates/a/src/tests.rs", source).is_empty());
}

#[test]
fn parses_baseline() {
    assert_eq!(
        baseline("file | arguments | f | 1\t5\n")["file | arguments | f | 1"],
        5
    );
}

#[test]
fn baseline_debt_cannot_grow_or_become_stale() {
    let allowed = baseline("file | arguments | f | 1\t5\n");
    assert!(changes(&allowed, &allowed).is_empty());
    assert_eq!(
        changes(&baseline("file | arguments | f | 1\t6\n"), &allowed).len(),
        1
    );
    assert_eq!(changes(&Findings::new(), &allowed).len(), 1);
    assert_eq!(changes(&allowed, &Findings::new()).len(), 1);
}
