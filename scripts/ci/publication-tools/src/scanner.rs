//! Define publication privacy rules independently of Git.

use crate::Result;
use fancy_regex::Regex;
use std::borrow::Cow;

const PREFIXES: &str = "TASK|TTX|T|V1|SUS|TODO|DOC";
const LABEL_NUMBER: &str = r"\d+(?:\.\d+)*(?:/\d+(?:\.\d+)*)*";
const UPSTREAM_SPEC: &str =
    "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf";
const PRIVATE_DIRS: &[&str] = &["backlog", "specs", "roadmap"];
const LOCAL_TOOL_PATHS: &[&str] = &[
    ".serena",
    ".codex",
    ".cursor",
    ".agents",
    ".claude",
    ".grok",
    ".omc",
    ".omx",
    ".superpowers",
    ".kimi",
    ".kimi-code",
    ".gstack",
    ".idea",
    ".vscode",
    ".aider",
    "skills-lock.json",
    ".gigastt",
];

/// The same pattern recognizes identifiers and explicit prose planning labels.
pub struct Scanner {
    pattern: Regex,
    candidate: regex::Regex,
}

impl Scanner {
    pub fn new() -> Result<Self> {
        // Explicit extra Unicode letters preserve Python's case-insensitive
        // ASCII-range boundary (including dotted and dotless I).
        let boundary = r"[A-Za-z0-9_İıſK]";
        let label = LABEL_NUMBER;
        let body = format!(
            concat!(
                r"(?:{prefixes})-\d+(?:\.\d+)*",
                r"|(?:{prefixes})-(?:N{{2,3}}|X{{2,3}}|<>)",
                r"|TODO",
                r"-CUDA",
                r"|tasks?[ \t-]+(?:{label}",
                r"|\*\*{label}(?:[ \t]+[^*\r\n]*)?\*\*",
                r"|`{label}(?:[ \t]+[^`\r\n]*)?`",
                r"|\({label}(?:[ \t]+[^)\r\n]*)?\))",
                r"|Part[ \t]+\d+[ \t]+[iİı]tem[ \t]+\d+",
            ),
            prefixes = PREFIXES,
            label = label,
        );
        let pattern = format!("(?i)(?<!{boundary})(?:{body})(?!{boundary})");
        // Most repository blobs have no candidate at all. A linear-time
        // regular expression without lookaround cheaply rules those out.
        let candidate =
            regex::Regex::new(&format!("(?i)(?:{body})")).map_err(|_| crate::Failure::Invalid)?;
        Ok(Self {
            pattern: Regex::new(&pattern)?,
            candidate,
        })
    }

    /// Return redacted diagnostics, one per violating line.
    pub fn scan_text(&self, label: &str, text: &str) -> Result<Vec<String>> {
        if !text.contains(UPSTREAM_SPEC) && !self.candidate.is_match(text) {
            return Ok(Vec::new());
        }
        let safe_label = self
            .pattern
            .try_replacen(label, 0, "[private identifier]")?;
        let normalized = if text.contains("\r\n") {
            Cow::Owned(text.replace("\r\n", "\n"))
        } else {
            Cow::Borrowed(text)
        };
        let mut errors = Vec::new();
        for (index, line) in normalized.split_terminator(line_boundary).enumerate() {
            let clean = if line.contains(UPSTREAM_SPEC) {
                Cow::Owned(line.replace(UPSTREAM_SPEC, ""))
            } else {
                Cow::Borrowed(line)
            };
            if self.candidate.is_match(&clean) && self.pattern.is_match(&clean)? {
                errors.push(format!(
                    "{safe_label}:{}: internal planning identifier",
                    index + 1
                ));
            }
        }
        Ok(errors)
    }

    /// Inspect paths even when their corresponding blob is binary or absent.
    pub fn check_path(&self, path: &str) -> Result<Vec<String>> {
        let mut errors = self.scan_text("tracked filename", path)?;
        if path
            .split('/')
            .next()
            .is_some_and(|part| PRIVATE_DIRS.contains(&part))
        {
            errors.push("tracked content includes a private planning directory".into());
        }
        if path
            .split('/')
            .any(|part| LOCAL_TOOL_PATHS.contains(&part) || part.starts_with(".aider."))
        {
            errors.push("tracked content includes local tool state".into());
        }
        Ok(errors)
    }

    /// Binary contents are not interpreted as text; paths are always checked.
    pub fn check_file(&self, path: &str, data: &[u8]) -> Result<Vec<String>> {
        let mut errors = self.check_path(path)?;
        if !data.contains(&0) {
            errors.extend(self.scan_text(path, &String::from_utf8_lossy(data))?);
        }
        Ok(errors)
    }
}

fn line_boundary(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000b}'
            | '\u{000c}'
            | '\u{001c}'
            | '\u{001d}'
            | '\u{001e}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}
