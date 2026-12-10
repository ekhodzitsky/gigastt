//! Enforce the backend source boundaries used by the runtime-isolation CI gate.
use anyhow::Result;
use regex::Regex;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

pub struct Findings {
    pub ort: Vec<String>,
    pub candle: Vec<String>,
    pub objc2: Vec<String>,
}

struct Patterns {
    ort: Regex,
    candle: Regex,
    objc2: Regex,
    cfg_test: Regex,
    mod_tests: Regex,
}

impl Patterns {
    fn new() -> Result<Self> {
        Ok(Self {
            ort: Regex::new(
                r"^use ort::|^extern crate ort|runtime::ort|\bOrtFactory\b|\bOrtRuntime\b|\bOrtSession\b|\bOrtExecutionProvider\b",
            )?,
            candle: Regex::new(
                r"^use candle_core::|^use candle_nn::|^extern crate candle_core|^extern crate candle_nn|\bcandle_core\b|\bcandle_nn\b",
            )?,
            objc2: Regex::new(r"\bobjc2(_\w+)?\b|\bobjc2-[\w-]+\b")?,
            cfg_test: Regex::new(r"^#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*$")?,
            mod_tests: Regex::new(r"^mod tests\b")?,
        })
    }
}

fn brace_delta(line: &str) -> isize {
    let code = line.split("//").next().unwrap_or_default();
    code.bytes().fold(0, |depth, byte| match byte {
        b'{' => depth + 1,
        b'}' => depth - 1,
        _ => depth,
    })
}

fn inline_test_lines(lines: &[&str], patterns: &Patterns) -> BTreeSet<usize> {
    let mut skipped = BTreeSet::new();
    let mut i = 0;
    while i < lines.len() {
        if patterns.cfg_test.is_match(lines[i].trim()) {
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            if j < lines.len() && patterns.mod_tests.is_match(lines[j].trim()) {
                skipped.extend(i..=j);
                let mut depth = brace_delta(lines[j]);
                j += 1;
                while j < lines.len() && depth > 0 {
                    skipped.insert(j);
                    depth += brace_delta(lines[j]);
                    j += 1;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    skipped
}

fn runtime_path(path: &Path, backend: &str) -> bool {
    let parts: Vec<_> = path.iter().collect();
    parts
        .windows(2)
        .any(|pair| pair[0] == "runtime" && pair[1] == backend)
}

fn test_path(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    path.iter().any(|part| part == "tests") || name == "tests.rs" || name.ends_with("_tests.rs")
}

fn rust_files(root: &Path, result: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if entry.file_name() != "target" {
                rust_files(&path, result)?;
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            result.push(path);
        }
    }
    Ok(())
}

fn inspect(path: &Path, source: &str, patterns: &Patterns, findings: &mut Findings) {
    if test_path(path) {
        return;
    }
    let ort = runtime_path(path, "ort");
    let candle = runtime_path(path, "candle");
    let coreml = runtime_path(path, "coreml");
    let lines: Vec<_> = source.lines().collect();
    let skipped = inline_test_lines(&lines, patterns);
    for (i, line) in lines.iter().enumerate() {
        if skipped.contains(&i) {
            continue;
        }
        let record = || format!("{}:{}:{line}", path.display(), i + 1);
        if !ort && patterns.ort.is_match(line) {
            findings.ort.push(record());
        }
        if !ort && !candle && patterns.candle.is_match(line) {
            findings.candle.push(record());
        }
        if !coreml && patterns.objc2.is_match(line) {
            findings.objc2.push(record());
        }
    }
}

pub fn scan(root: &Path) -> Result<Findings> {
    let mut findings = Findings {
        ort: vec![],
        candle: vec![],
        objc2: vec![],
    };
    let patterns = Patterns::new()?;
    let mut files = vec![];
    rust_files(&root.join("crates"), &mut files)?;
    files.sort();
    for path in files {
        inspect(
            path.strip_prefix(root)?,
            &fs::read_to_string(&path)?,
            &patterns,
            &mut findings,
        );
    }
    Ok(findings)
}

#[cfg(test)]
mod tests;
