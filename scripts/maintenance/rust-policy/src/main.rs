//! Enforce source-size and test-placement rules without building inference dependencies.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use syn::{
    spanned::Spanned,
    visit::{self, Visit},
};

mod directory_policy;
mod python_scope;
mod safety;

const MAX_RUST_LINES: usize = 40_000;
const MAX_PACKAGE_LINES: usize = 4_000;
type Findings = BTreeMap<String, usize>;
type Packages = BTreeMap<PathBuf, usize>;
fn check_lints(manifest: &toml::Table) {
    let lints = &manifest["workspace"]["lints"];
    for (group, name) in [
        ("rust", "unused_must_use"),
        ("rust", "unsafe_op_in_unsafe_fn"),
        ("clippy", "allow_attributes_without_reason"),
        ("clippy", "todo"),
        ("clippy", "unimplemented"),
        ("clippy", "dbg_macro"),
    ] {
        assert!(
            matches!(
                lints[group].get(name).and_then(toml::Value::as_str),
                Some("deny" | "forbid")
            ),
            "workspace must deny {group}.{name}"
        );
    }
}

fn packages(paths: &[String]) -> Packages {
    let mut packages = Packages::new();
    for file in paths {
        let path = Path::new(file);
        if !path.ends_with("Cargo.toml") {
            continue;
        }
        let text = fs::read_to_string(path).expect("read Cargo manifest");
        let manifest: toml::Table = toml::from_str(&text).expect("parse Cargo manifest");
        if file == "Cargo.toml" {
            check_lints(&manifest);
        }
        if manifest.contains_key("package") {
            if path.starts_with("crates") {
                let inherited = manifest.get("lints").and_then(|t| t.get("workspace"));
                assert_eq!(
                    inherited.and_then(toml::Value::as_bool),
                    Some(true),
                    "{file} must inherit workspace lints"
                );
            }
            packages.insert(path.parent().expect("manifest directory").to_owned(), 0);
        }
    }
    packages
}

fn count_lines(packages: &mut Packages, sizes: &mut Findings, path: &str, lines: usize) {
    for dir in Path::new(path).ancestors().skip(1) {
        if let Some(size) = packages.get_mut(dir) {
            *size += lines;
            break;
        }
    }
    // Retain the existing implementation ratchet during migration.
    if separate_test(path) || path.ends_with("_tests.rs") || path.ends_with("/proptests.rs") {
        return;
    }
    if let Some((package, _)) = path.split_once("/src/") {
        *sizes.entry(package.to_owned()).or_default() += lines;
    }
}

fn oversized(packages: Packages, sizes: Findings, total: usize) -> Findings {
    let mut debt = Findings::new();
    for (dir, lines) in packages {
        if lines > MAX_PACKAGE_LINES {
            debt.insert(format!("{} | package lines | - | 1", dir.display()), lines);
        }
    }
    for (package, lines) in sizes {
        if lines > 8_000 {
            debt.insert(format!("{package} | crate lines | - | 1"), lines);
        }
    }
    if total > MAX_RUST_LINES {
        debt.insert(". | repository lines | - | 1".into(), total);
    }
    debt
}

fn separate_test(path: &str) -> bool {
    path.split('/')
        .any(|part| part == "tests" || part == "tests.rs")
}

struct Audit<'a> {
    path: &'a str,
    findings: Findings,
    occurrences: BTreeMap<String, usize>,
    separate_test: bool,
}

impl Audit<'_> {
    fn record(&mut self, kind: &str, name: &str, value: usize) {
        let limit = match kind {
            "function lines" => 40,
            "arguments" => 4,
            "file lines" => 400,
            _ => 0,
        };
        let base = format!("{} | {kind} | {name}", self.path);
        let occurrence = self.occurrences.entry(base.clone()).or_default();
        *occurrence += 1;
        if value > limit {
            self.findings
                .insert(format!("{base} | {occurrence}"), value);
        }
    }

    fn function(&mut self, sig: &syn::Signature, end: proc_macro2::Span) {
        let name = sig.ident.to_string();
        let lines = end.end().line - sig.span().start().line + 1;
        self.record("function lines", &name, lines);
        self.record("arguments", &name, sig.inputs.len());
    }
}

impl<'ast> Visit<'ast> for Audit<'_> {
    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        self.function(&item.sig, item.block.brace_token.span.close());
        if !self.separate_test
            && item.attrs.iter().any(|attr| {
                attr.path()
                    .segments
                    .last()
                    .is_some_and(|segment| segment.ident == "test")
            })
        {
            self.record("inline test", &item.sig.ident.to_string(), 1);
        }
        visit::visit_item_fn(self, item);
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        self.function(&item.sig, item.block.brace_token.span.close());
        visit::visit_impl_item_fn(self, item);
    }

    fn visit_trait_item_fn(&mut self, item: &'ast syn::TraitItemFn) {
        let end = match &item.default {
            Some(block) => block.brace_token.span.close(),
            None => item.semi_token.expect("trait signature terminator").span,
        };
        self.function(&item.sig, end);
        visit::visit_trait_item_fn(self, item);
    }

    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        if !self.separate_test && item.ident == "tests" && item.content.is_some() {
            self.record("inline test module", "tests", 1);
        }
        visit::visit_item_mod(self, item);
    }
}

fn scan_rust(path: &str, source: &str) -> Findings {
    let mut audit = Audit {
        path,
        findings: Findings::new(),
        occurrences: BTreeMap::new(),
        separate_test: separate_test(path),
    };
    audit.record("file lines", "-", source.lines().count());
    let syntax = syn::parse_file(source).unwrap_or_else(|error| panic!("{path}: {error}"));
    audit.visit_file(&syntax);
    safety::audit(path, source, &mut audit.findings).unwrap_or_else(|error| panic!("{error}"));
    audit.findings
}

fn git(args: &[&str]) -> String {
    let output = Command::new("git").args(args).output().expect("run git");
    assert!(output.status.success(), "git {args:?} failed");
    String::from_utf8(output.stdout).expect("UTF-8 git output")
}

fn maintained_paths() -> Vec<String> {
    git(&["ls-files", "-zco", "--exclude-standard"])
        .split('\0')
        .filter(|path| Path::new(path).is_file())
        .map(str::to_owned)
        .collect()
}

fn project_limit() -> Option<usize> {
    let base = std::env::var("GIGASTT_RUST_BASE").ok();
    let reference = base.as_deref().unwrap_or("origin/main");
    let revision = Command::new("git")
        .args(["merge-base", "HEAD", reference])
        .output()
        .expect("resolve Rust size baseline");
    if !revision.status.success() {
        assert!(base.is_none(), "cannot resolve Rust size baseline");
        return None; // A checkout without origin/main still enforces the saved debt.
    }
    let commit = String::from_utf8(revision.stdout).expect("commit id");
    let counts = git(&["grep", "-c", "^", commit.trim(), "--", "*.rs"]);
    let total = counts
        .lines()
        .map(|line| {
            let (_, count) = line.rsplit_once(':').expect("line count");
            count.parse::<usize>().expect("numeric line count")
        })
        .sum();
    Some(total)
}

fn check_project_size(lines: usize, limit: usize) {
    assert!(
        lines <= limit,
        "Rust project has {lines} physical lines, maximum {limit} including tests"
    );
}

fn scan(paths: &[String]) -> Findings {
    let mut packages = packages(paths);
    let mut total = 0;
    let mut sizes = Findings::new();
    let mut findings = Findings::new();
    for path in paths {
        if path.ends_with(".rs") {
            let source = fs::read_to_string(path).expect("read Rust source");
            let lines = source.lines().count();
            total += lines;
            count_lines(&mut packages, &mut sizes, path, lines);
            findings.extend(scan_rust(path, &source));
        } else if path.ends_with(".md") && path != "CHANGELOG.md" {
            let source = fs::read_to_string(path).expect("read Markdown");
            let lines = source.lines().count();
            if lines > 200 {
                findings.insert(format!("{path} | markdown lines | - | 1"), lines);
            }
        }
    }
    if let Some(limit) = project_limit() {
        check_project_size(total, limit);
    }
    findings.extend(oversized(packages, sizes, total));
    findings
}

fn baseline(source: &str) -> Findings {
    source
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (key, value) = line.rsplit_once('\t').expect("baseline row");
            (key.to_owned(), value.parse().expect("baseline value"))
        })
        .collect()
}

fn main() {
    let root = git(&["rev-parse", "--show-toplevel"]);
    std::env::set_current_dir(root.trim()).expect("enter repository");
    let paths = maintained_paths();
    let findings = scan(&paths);
    if std::env::args().nth(1).as_deref() == Some("--snapshot") {
        for (key, value) in findings {
            println!("{key}\t{value}");
        }
        return;
    }
    let saved =
        fs::read_to_string("scripts/maintenance/rust-policy/baseline.tsv").expect("read baseline");
    let allowed = baseline(&saved);
    let mut failures = changes(&findings, &allowed);
    let inventory = fs::read_to_string("docs/python-inventory.tsv").expect("read Python inventory");
    failures.extend(python_scope::validate(&inventory, paths.clone()));
    failures.extend(directory_policy::validate(&paths));
    for failure in &failures {
        eprintln!("{failure}");
    }
    assert!(
        failures.is_empty(),
        "Rust policy violations or stale baseline"
    );
}

fn changes(current: &Findings, allowed: &Findings) -> Vec<String> {
    let keys: std::collections::BTreeSet<_> = current.keys().chain(allowed.keys()).collect();
    let mut failures = Vec::new();
    for key in keys {
        let actual = current.get(key).copied().unwrap_or(0);
        let previous = allowed.get(key).copied().unwrap_or(0);
        if actual != previous {
            failures.push(format!("{key}: {actual} (baseline: {previous})"));
        }
    }
    failures
}

#[cfg(test)]
mod tests;
