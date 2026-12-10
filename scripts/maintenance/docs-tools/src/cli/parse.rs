//! Lightweight parsing that preserves the legacy clap declaration grammar.
use super::Definitions;
use crate::{Strings, captures_set, regex};
use regex::Regex;
use std::sync::LazyLock;

static ARG: LazyLock<Regex> =
    LazyLock::new(|| regex(r"(?s)#\[arg\((.*?)\)\]\s*(?:pub(?:\([^)]+\))?\s+)?(\w+)\s*:"));
static LONG: LazyLock<Regex> = LazyLock::new(|| regex(r#"long\s*=\s*"([^"]+)""#));
static ENV: LazyLock<Regex> = LazyLock::new(|| regex(r#"env\s*=\s*"(GIGASTT_[A-Z0-9_]+)""#));
static ENV_CALL: LazyLock<Regex> =
    LazyLock::new(|| regex(r#"env::(?:var|var_os|set_var)\(\s*"(GIGASTT_[A-Z0-9_]+)""#));
static FLATTEN: LazyLock<Regex> =
    LazyLock::new(|| regex(r"#\[command\(flatten\)\]\s*(?:pub(?:\([^)]*\))?\s+)?\w+\s*:\s*(\w+)"));

fn flags(body: &str) -> impl Iterator<Item = (String, &str)> {
    ARG.captures_iter(body).filter_map(|cap| {
        let attrs = cap.get(1)?.as_str();
        if !attrs.contains("long") {
            return None;
        }
        let name = LONG
            .captures(attrs)
            .map(|c| c[1].to_owned())
            .unwrap_or_else(|| cap[2].replace('_', "-"));
        Some((name, attrs))
    })
}

pub(super) fn global_definitions(sources: &[String], env_source: &str) -> (Strings, Strings) {
    let mut names = Strings::new();
    let mut envs = captures_set(&ENV_CALL, env_source);
    for source in sources {
        envs.extend(captures_set(&ENV_CALL, source));
        for (name, attrs) in flags(source) {
            names.insert(name);
            envs.extend(captures_set(&ENV, attrs));
        }
    }
    (names, envs)
}

pub(super) fn flags_in_body(body: &str, structs: &Definitions, depth: usize) -> Definitions {
    if depth > 4 {
        return Definitions::new();
    }
    let mut result = flags(body)
        .map(|(name, attrs)| (name, attrs.to_owned()))
        .collect::<Definitions>();
    for cap in FLATTEN.captures_iter(body) {
        if let Some(sub) = structs.get(&cap[1]) {
            result.extend(flags_in_body(sub, structs, depth + 1));
        }
    }
    result
}

pub(super) fn collect_consts(sources: &[String]) -> Definitions {
    let pattern =
        regex(r#"\bconst\s+([A-Z][A-Z0-9_]*)\s*:[^=;]+=\s*("[^"]*"|-?\d+|true|false)\s*;"#);
    let mut result = Definitions::new();
    for source in sources {
        for cap in pattern.captures_iter(source) {
            result.insert(cap[1].to_owned(), cap[2].trim_matches('"').to_owned());
        }
    }
    result
}

pub(super) fn resolve_default(attrs: &str, constants: &Definitions) -> Option<String> {
    static VALUE: LazyLock<Regex> = LazyLock::new(|| regex(r#"default_value\s*=\s*"([^"]*)""#));
    static VALUE_T: LazyLock<Regex> = LazyLock::new(|| regex(r"default_value_t\s*=\s*([^\s,]+)"));
    static LITERAL: LazyLock<Regex> = LazyLock::new(|| regex(r"^(?:-?\d+|true|false)$"));
    static CONSTANT: LazyLock<Regex> = LazyLock::new(|| regex(r"^(?:\w+::)*[A-Z][A-Z0-9_]*$"));
    if let Some(cap) = VALUE.captures(attrs) {
        return Some(cap[1].to_owned());
    }
    let cap = VALUE_T.captures(attrs)?;
    let expr = cap[1].trim();
    if LITERAL.is_match(expr) {
        return Some(expr.to_owned());
    }
    if CONSTANT.is_match(expr) {
        return constants.get(expr.rsplit("::").next()?).cloned();
    }
    None
}

/// Blanks comments and quoted text while preserving UTF-8 byte offsets.
pub(super) fn code_skeleton(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut output = bytes.to_vec();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"//") {
            let end = bytes[i..]
                .iter()
                .position(|b| *b == b'\n')
                .map_or(bytes.len(), |j| i + j);
            output[i..end].fill(b' ');
            i = end;
        } else if bytes[i] == b'"' {
            i = blank_string(bytes, &mut output, i);
        } else {
            i += 1;
        }
    }
    String::from_utf8(output).expect("preserved source encoding")
}

fn blank_string(bytes: &[u8], output: &mut [u8], start: usize) -> usize {
    let mut i = start;
    output[i] = b' ';
    i += 1;
    while i < bytes.len() && bytes[i] != b'"' {
        if bytes[i] == b'\\' {
            output[i] = b' ';
            i += 1;
        }
        if i < bytes.len() && bytes[i] != b'\n' {
            output[i] = b' ';
        }
        i += 1;
    }
    if i < bytes.len() {
        output[i] = b' ';
        i += 1;
    }
    i
}

pub(super) fn brace_span(source: &str, open: usize) -> Option<(usize, usize)> {
    let mut depth = 0;
    for (index, byte) in source.as_bytes().iter().enumerate().skip(open) {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((open + 1, index));
                }
            }
            _ => {}
        }
    }
    None
}
