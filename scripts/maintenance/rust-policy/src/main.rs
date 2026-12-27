//! Enforce source-size and test-placement rules without building inference dependencies.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use syn::visit::{self, Visit};

mod directory_policy;
mod python_scope;
mod safety;

const MAX_RUST_LINES: usize = 172_000;

type Findings = BTreeMap<String, usize>;

fn separate_test(path: &str) -> bool {
    path.split('/')
        .any(|part| part == "tests" || part == "tests.rs")
}

fn count_lines(sizes: &mut Findings, path: &str, lines: usize) {
    if separate_test(path) || path.ends_with("_tests.rs") || path.ends_with("/proptests.rs") {
        return;
    }
    if let Some((package, _)) = path.split_once("/src/") {
        *sizes.entry(package.to_owned()).or_default() += lines;
    }
}

fn oversized(sizes: Findings) -> Findings {
    sizes
        .into_iter()
        .filter(|(_, lines)| *lines > 8_000)
        .map(|(package, lines)| (format!("{package} | crate lines | - | 1"), lines))
        .collect()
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
        let lines = end.end().line - sig.fn_token.span.start().line + 1;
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
        if let Some(block) = &item.default {
            self.function(&item.sig, block.brace_token.span.close());
        } else {
            self.record(
                "arguments",
                &item.sig.ident.to_string(),
                item.sig.inputs.len(),
            );
        }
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
    let separate_test = separate_test(path);
    let mut audit = Audit {
        path,
        findings: Findings::new(),
        occurrences: BTreeMap::new(),
        separate_test,
    };
    audit.record("file lines", "-", source.lines().count());
    let syntax = syn::parse_file(source).unwrap_or_else(|error| panic!("{path}: {error}"));
    audit.visit_file(&syntax);
    safety::audit(path, source, &mut audit.findings).unwrap_or_else(|error| panic!("{error}"));
    audit.findings
}

fn maintained_paths(root: &Path) -> Vec<String> {
    let output = Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(root)
        .output()
        .expect("list maintained files");
    assert!(output.status.success());
    let paths = String::from_utf8(output.stdout).expect("UTF-8 paths");
    paths
        .split('\0')
        .filter(|path| !path.is_empty() && root.join(path).is_file())
        .map(str::to_owned)
        .collect()
}

fn project_limit() -> usize {
    let base = std::env::var("GIGASTT_RUST_BASE").unwrap_or_else(|_| "origin/main".into());
    let revision = Command::new("git")
        .args(["merge-base", "HEAD", &base])
        .output()
        .expect("resolve Rust size baseline");
    if !revision.status.success() && std::env::var_os("GIGASTT_RUST_BASE").is_none() {
        return MAX_RUST_LINES;
    }
    assert!(
        revision.status.success(),
        "cannot resolve Rust size baseline"
    );
    let commit = String::from_utf8(revision.stdout).expect("commit id");
    let commit = commit.trim();
    // The first batch establishes the limit for subsequent batches.
    let policy = Command::new("git")
        .args([
            "show",
            &format!("{commit}:scripts/maintenance/rust-policy/src/main.rs"),
        ])
        .output()
        .expect("read previous policy");
    assert!(
        policy.status.success(),
        "missing Rust size policy at baseline"
    );
    if !String::from_utf8_lossy(&policy.stdout).contains("MAX_RUST_LINES") {
        return MAX_RUST_LINES;
    }
    baseline_rust_lines(commit).min(MAX_RUST_LINES)
}

fn baseline_rust_lines(commit: &str) -> usize {
    let counts = Command::new("git")
        .args(["grep", "-c", "^", commit, "--", "*.rs"])
        .output()
        .expect("count baseline Rust lines");
    assert!(counts.status.success(), "cannot count baseline Rust lines");
    let counts = String::from_utf8(counts.stdout).expect("Rust paths");
    counts
        .lines()
        .map(|line| {
            let (_, count) = line.rsplit_once(':').expect("line count");
            count.parse::<usize>().expect("numeric line count")
        })
        .sum()
}

fn check_project_size(lines: usize, limit: usize) {
    assert!(
        lines <= limit,
        "Rust project has {lines} physical lines, maximum {limit} including tests"
    );
}

fn scan(root: &Path, paths: &[String]) -> Findings {
    let mut total = 0;
    let mut sizes = Findings::new();
    let mut findings = Findings::new();
    for path in paths {
        if path == "CHANGELOG.md" {
            continue;
        }
        if path.ends_with(".rs") {
            let source = fs::read_to_string(root.join(path)).expect("read Rust source");
            let lines = source.lines().count();
            total += lines;
            count_lines(&mut sizes, path, lines);
            findings.extend(scan_rust(path, &source));
        } else if path.ends_with(".md") {
            let source = fs::read_to_string(root.join(path)).expect("read Markdown");
            let lines = source.lines().count();
            if lines > 200 {
                findings.insert(format!("{path} | markdown lines | - | 1"), lines);
            }
        }
    }
    check_project_size(total, project_limit());
    findings.extend(oversized(sizes));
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

fn repository_root() -> PathBuf {
    let output = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .expect("locate repository");
    assert!(output.status.success(), "run inside the repository");
    PathBuf::from(String::from_utf8(output.stdout).expect("UTF-8 path").trim())
}

fn main() {
    let root = repository_root();
    let paths = maintained_paths(&root);
    let findings = scan(&root, &paths);
    if std::env::args().nth(1).as_deref() == Some("--snapshot") {
        for (key, value) in findings {
            println!("{key}\t{value}");
        }
        return;
    }
    let saved = fs::read_to_string(root.join("scripts/maintenance/rust-policy/baseline.tsv"))
        .expect("read baseline");
    let allowed = baseline(&saved);
    let mut failures = changes(&findings, &allowed);
    let inventory =
        fs::read_to_string(root.join("docs/python-inventory.tsv")).expect("read Python inventory");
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
    let mut failures = Vec::new();
    for (key, value) in current {
        let previous = allowed.get(key).copied().unwrap_or(0);
        if *value > previous {
            failures.push(format!("{key}: {value} (existing allowance: {previous})"));
        }
    }
    for (key, value) in allowed {
        let actual = current.get(key).copied().unwrap_or(0);
        if actual < *value {
            failures.push(format!("{key}: reduce baseline from {value} to {actual}"));
        }
    }
    failures
}

#[cfg(test)]
mod tests;
