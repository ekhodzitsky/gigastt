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

#[test]
fn test_unsafe_in_macros_tests_and_ffi_is_counted() {
    let source = r#"
        // unsafe {}
        const LABEL: &str = "unsafe";
        macro_rules! invoke { () => { unsafe { call() } } }
        #[unsafe(no_mangle)] pub unsafe extern "C" fn f() {}
        unsafe impl Send for Handle {}
        unsafe trait Marker {}
        unsafe extern "C" { fn call(); }
    "#;
    assert_eq!(scan_rust("src/tests.rs", source).len(), 6);
}

#[test]
fn test_unsafe_allowance_rejects_replacement_and_duplication() {
    let scan = |body: &str| scan_rust("src/lib.rs", &format!("fn f() {{ {body} }}"));
    let old = scan("unsafe { f() }");
    assert_eq!(old, scan("unsafe{f()}"));
    assert!(!changes(&scan("unsafe { g() }"), &old).is_empty());
    assert!(!changes(&scan("unsafe { f() } unsafe { f() }"), &old).is_empty());
}

#[test]
fn test_crate_limit_counts_implementation_across_files() {
    let mut sizes = BTreeMap::new();
    for (path, lines) in [
        ("a/src/lib.rs", 4000),
        ("a/src/nested/mod.rs", 4000),
        ("a/src/tests.rs", 500),
        ("a/src/tests/helper.rs", 100),
        ("a/tests/check.rs", 800),
        ("b/src/lib.rs", 8_000),
    ] {
        count_lines(&mut sizes, path, lines);
    }
    assert!(oversized(sizes.clone()).is_empty());
    count_lines(&mut sizes, "a/src/bin/tool.rs", 1);
    assert_eq!(oversized(sizes)["a | crate lines | - | 1"], 8_001);
}

#[test]
fn test_project_accepts_172000_lines() {
    check_project_size(172_000, MAX_RUST_LINES);
}

#[test]
#[should_panic(expected = "172001 physical lines")]
fn test_project_rejects_172001_lines() {
    check_project_size(172_001, MAX_RUST_LINES);
}

#[test]
#[should_panic(expected = "maximum 160000")]
fn test_project_rejects_regrowth_below_absolute_cap() {
    check_project_size(160_001, 160_000);
}
