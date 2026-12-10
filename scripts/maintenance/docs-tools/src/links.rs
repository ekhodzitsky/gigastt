//! Validate every tracked or unignored Markdown link, including its heading anchor.
use crate::{Failures, Strings, regex};
use anyhow::{Context, Result, ensure};
use percent_encoding::percent_decode_str;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn git_files(root: &Path) -> Result<Vec<PathBuf>> {
    let output = Command::new("git")
        .args([
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "*.md",
        ])
        .current_dir(root)
        .output()
        .context("list public Markdown files")?;
    ensure!(
        output.status.success(),
        "git ls-files failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let list = String::from_utf8(output.stdout)?;
    let paths: std::collections::BTreeSet<_> = list
        .split('\0')
        .filter(|name| !name.is_empty())
        .map(|name| root.join(name))
        .filter(|path| path.is_file())
        .collect();
    Ok(paths.into_iter().collect())
}

fn github_slug(heading: &str) -> String {
    let link = regex(r"\[([^\]]*)\]\([^)]*\)");
    let html = regex(r"<[^>]+>");
    let text = link.replace_all(heading, "$1");
    let text = html.replace_all(&text, "");
    let clean = text.replace(['`', '*'], "");
    clean
        .trim()
        .to_lowercase()
        .chars()
        .filter(|ch| ch.is_alphanumeric() || ch.is_whitespace() || matches!(ch, '_' | '-'))
        .map(|ch| if ch.is_whitespace() { '-' } else { ch })
        .collect()
}

fn heading_slugs(path: &Path) -> Result<Strings> {
    let pattern = regex(r"^(#{1,6})\s+(.*?)\s*#*\s*$");
    let mut slugs = Strings::new();
    let mut in_fence = false;
    for line in fs::read_to_string(path)?.lines() {
        if line.trim().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && let Some(cap) = pattern.captures(line) {
            slugs.insert(github_slug(&cap[2]));
        }
    }
    Ok(slugs)
}

struct LinkCheck {
    root: PathBuf,
    slugs: BTreeMap<PathBuf, Strings>,
}

impl LinkCheck {
    fn new(root: &Path) -> Result<Self> {
        Ok(Self {
            root: root.canonicalize()?,
            slugs: BTreeMap::new(),
        })
    }

    fn relative(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
    }

    fn check(&mut self, md: &Path, target: &str) -> Result<Option<String>> {
        let (file, anchor) = target.split_once('#').unwrap_or((target, ""));
        let decoded = percent_decode_str(file).decode_utf8_lossy();
        let parent = md.parent().context("Markdown file has no parent")?;
        let resolved = if file.is_empty() {
            md.to_owned()
        } else {
            parent.join(decoded.as_ref())
        };
        if !file.is_empty() && !resolved.exists() {
            return Ok(Some(format!(
                "{}: link target `{target}` does not exist",
                self.relative(md)
            )));
        }
        if anchor.is_empty()
            || !resolved.is_file()
            || resolved.extension().is_none_or(|ext| ext != "md")
        {
            return Ok(None);
        }
        let resolved = resolved.canonicalize()?;
        let found =
            self.anchor_exists(&resolved, &percent_decode_str(anchor).decode_utf8_lossy())?;
        if !found {
            return Ok(Some(format!(
                "{}: anchor `#{anchor}` not found in {}",
                self.relative(md),
                self.relative(&resolved)
            )));
        }
        Ok(None)
    }

    fn anchor_exists(&mut self, path: &Path, anchor: &str) -> Result<bool> {
        if !self.slugs.contains_key(path) {
            self.slugs.insert(path.to_owned(), heading_slugs(path)?);
        }
        Ok(self
            .slugs
            .get(path)
            .is_some_and(|slugs| slugs.contains(anchor)))
    }
}

/// Checks public files, including new unstaged docs, ignoring deleted and ignored files.
pub fn check_links(root: &Path) -> Result<Failures> {
    let mut checker = LinkCheck::new(root)?;
    let link = regex(r#"!?\[[^\]]*\]\((<[^>]+>|[^)\s]+)(?:\s+"[^"]*")?\)"#);
    let scheme = regex(r"^[a-zA-Z][a-zA-Z0-9+.-]*:");
    let mut failures = Vec::new();
    for md in git_files(&checker.root)? {
        let text = fs::read_to_string(&md)?;
        for item in link.captures_iter(&text) {
            let target = item[1].trim_matches(['<', '>']);
            if scheme.is_match(target) || target.starts_with("//") {
                continue;
            }
            if let Some(failure) = checker.check(&md, target)? {
                failures.push(failure);
            }
        }
    }
    Ok(failures)
}
