//! Track legacy fallible operations and pin unsafe constructs, including macro bodies.
use crate::Findings;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use sha2::{Digest, Sha256};

pub fn audit(path: &str, source: &str, findings: &mut Findings) -> Result<(), String> {
    if !path.starts_with("crates/") && !source.contains("unsafe") {
        return Ok(());
    }
    let tokens = source.parse().map_err(|error| format!("{path}: {error}"))?;
    inspect(path, tokens, findings);
    Ok(())
}

fn inspect(path: &str, tokens: TokenStream, findings: &mut Findings) {
    let mut remaining = tokens.into_iter();
    while let Some(token) = remaining.next() {
        match token {
            TokenTree::Group(group) => inspect(path, group.stream(), findings),
            TokenTree::Ident(name) if name == "unsafe" => {
                let key = format!("{path} | unsafe | {}", fingerprint(remaining.clone()));
                *findings.entry(key).or_default() += 1;
            }
            TokenTree::Ident(name) if path.starts_with("crates/") => {
                let name = name.to_string().trim_start_matches("r#").to_owned();
                let mut next = remaining.clone();
                let lint = match (name.as_str(), next.next()) {
                    (
                        "unwrap" | "unwrap_err" | "expect" | "expect_err",
                        Some(TokenTree::Group(g)),
                    ) if g.delimiter() == Delimiter::Parenthesis => name,
                    ("panic" | "unreachable", Some(TokenTree::Punct(p))) if p.as_char() == '!' => {
                        name
                    }
                    ("let", Some(TokenTree::Ident(id)))
                        if id == "_"
                            && matches!(next.next(),Some(TokenTree::Punct(p)) if matches!(p.as_char(), '=' | ':')) =>
                    {
                        "discard".into()
                    }
                    _ => continue,
                };
                *findings
                    .entry(format!("{path} | lint | {lint}"))
                    .or_default() += 1;
            }
            _ => {}
        }
    }
}

fn fingerprint(tokens: impl Iterator<Item = TokenTree>) -> String {
    let mut construct = TokenStream::new();
    for token in tokens {
        let end = match &token {
            TokenTree::Group(group) => group.delimiter() == Delimiter::Brace,
            TokenTree::Punct(punct) => punct.as_char() == ';',
            _ => false,
        };
        construct.extend([token]);
        if end {
            break;
        }
    }
    Sha256::digest(construct.to_string())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
