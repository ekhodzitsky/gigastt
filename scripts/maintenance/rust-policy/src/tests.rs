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
fn baseline_debt_cannot_grow_or_become_stale() {
    let allowed = baseline("file | arguments | f | 1\t5\n");
    assert_eq!(allowed["file | arguments | f | 1"], 5);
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
fn test_package_counts_all_targets_in_nearest_crate() {
    let mut packages = Packages::from([("a".into(), 0), ("a/b".into(), 0)]);
    let mut sizes = Findings::new();
    let targets = [
        "src/lib.rs",
        "src/tests.rs",
        "tests/x.rs",
        "build.rs",
        "b/src/lib.rs",
    ];
    for file in targets {
        count_lines(&mut packages, &mut sizes, &format!("a/{file}"), 1_000);
    }
    assert_eq!(sizes["a"], 1_000);
    assert_eq!(packages[Path::new("a/b")], 1_000);
    assert!(oversized(packages.clone(), sizes.clone(), 40_000).is_empty());
    count_lines(&mut packages, &mut sizes, "a/benches/check.rs", 1);
    let debt = oversized(packages, sizes, 40_001);
    assert_eq!(debt["a | package lines | - | 1"], 4_001);
    assert_eq!(debt[". | repository lines | - | 1"], 40_001);
}

#[test]
fn test_trait_signature_includes_semicolon_and_self() {
    let source = format!(
        "trait T {{ async\nfn f(&self,a:u8,b:u8,c:u8,d:u8){}; }}",
        "\n".repeat(39)
    );
    let debt = scan_rust("src/lib.rs", &source);
    assert_eq!(debt["src/lib.rs | function lines | f | 1"], 41);
    assert_eq!(debt["src/lib.rs | arguments | f | 1"], 5);
}

#[test]
#[should_panic(expected = "maximum 160000")]
fn test_project_rejects_regrowth_above_target() {
    check_project_size(160_001, 160_000);
}

#[test]
fn test_inactive_and_macro_lints_ignore_literals() {
    let source =
        r#"#[cfg(any())] fn f(){let _ = x.unwrap();let _:u8=x.r#unwrap(); panic!("expect()");}"#;
    let debt = scan_rust("crates/a/src/lib.rs", source);
    assert_eq!(debt.len(), 3);
    assert_eq!(debt["crates/a/src/lib.rs | lint | discard"], 2);
    assert_eq!(debt["crates/a/src/lib.rs | lint | unwrap"], 2);
}

#[test]
#[should_panic(expected = "workspace must deny rust.unused_must_use")]
fn test_rejects_weakened_lint() {
    check_lints(&toml::from_str("[workspace.lints.rust]\nunused_must_use = 'warn'").unwrap());
}
