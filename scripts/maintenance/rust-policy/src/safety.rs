//! Pin existing unsafe constructs by file and token content, including macro bodies.
use crate::Findings;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use sha2::{Digest, Sha256};

pub fn audit(path: &str, source: &str, findings: &mut Findings) -> Result<(), String> {
    if !source.contains("unsafe") {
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
