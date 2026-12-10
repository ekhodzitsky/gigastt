//! Collect subcommand declarations and validate scoped defaults.
use super::{Definitions, parse};
use crate::{Strings, regex};

pub(super) struct Scope {
    structs: Definitions,
    variants: Definitions,
    globals: Definitions,
}

impl Scope {
    pub(super) fn new(sources: &[String]) -> Self {
        let skeletons: Vec<_> = sources
            .iter()
            .map(|text| parse::code_skeleton(text))
            .collect();
        let structs = collect_structs(sources, &skeletons);
        let variants = collect_variants(sources, &skeletons, &structs);
        let body = structs.get("Cli").map(String::as_str).unwrap_or_default();
        let globals = parse::flags_in_body(body, &structs, 0);
        Self {
            structs,
            variants,
            globals,
        }
    }

    pub(super) fn allowed(&self, name: &str) -> Option<Definitions> {
        if name == "gigastt" {
            return Some(self.globals.clone());
        }
        let body = self.variants.get(&variant_name(name))?;
        let mut result = parse::flags_in_body(body, &self.structs, 0);
        result.extend(self.globals.clone());
        Some(result)
    }
}

fn variant_name(section: &str) -> String {
    let mut name = String::new();
    for part in section.split('-') {
        if let Some(first) = part.chars().next() {
            name.extend(first.to_uppercase());
            name.push_str(&part[first.len_utf8()..].to_lowercase());
        }
    }
    name
}

fn collect_structs(sources: &[String], skeletons: &[String]) -> Definitions {
    let pattern = regex(r"\bstruct\s+(\w+)\s*\{");
    let mut structs = Definitions::new();
    for (source, skeleton) in sources.iter().zip(skeletons) {
        for cap in pattern.captures_iter(skeleton) {
            let Some(whole) = cap.get(0) else { continue };
            if let Some((start, end)) = parse::brace_span(skeleton, whole.end() - 1) {
                structs.insert(cap[1].to_owned(), source[start..end].to_owned());
            }
        }
    }
    structs
}

fn collect_variants(
    sources: &[String],
    skeletons: &[String],
    structs: &Definitions,
) -> Definitions {
    let pattern = regex(r"\benum\s+Commands\s*\{");
    let mut variants = Definitions::new();
    for (source, skeleton) in sources.iter().zip(skeletons) {
        let Some(header) = pattern.find(skeleton) else {
            continue;
        };
        let Some((start, end)) = parse::brace_span(skeleton, header.end() - 1) else {
            continue;
        };
        let body = &skeleton[start..end];
        variants.extend(variant_items(body, &source[start..end], structs));
    }
    variants
}

fn variant_items(skeleton: &str, original: &str, structs: &Definitions) -> Definitions {
    let header = regex(r"(?m)^[ \t]*(\w+)[ \t]*([({])");
    let tuple = regex(r"^\s*(\w+)\s*\)");
    let mut variants = Definitions::new();
    for cap in header.captures_iter(skeleton) {
        let Some(whole) = cap.get(0) else { continue };
        let body = if &cap[2] == "(" {
            tuple
                .captures(&skeleton[whole.end()..])
                .and_then(|m| structs.get(&m[1]))
                .cloned()
        } else {
            parse::brace_span(skeleton, whole.end() - 1)
                .map(|(start, end)| original[start..end].to_owned())
        };
        if let Some(body) = body {
            variants.insert(cap[1].to_owned(), body);
        }
    }
    variants
}

pub(super) fn default_mismatches(
    name: &str,
    text: &str,
    allowed: &Definitions,
    constants: &Definitions,
) -> Strings {
    let definition = regex(r"(?m)^[ \t]{0,6}(?:-[a-zA-Z],[ \t]*)?--([a-z0-9][a-z0-9-]*)");
    let marker = regex(r"\[default:\s*([^\]]+)\]");
    let tokens: Vec<_> = definition.captures_iter(text).collect();
    let mut failures = Strings::new();
    for (index, token) in tokens.iter().enumerate() {
        let Some(attrs) = allowed.get(&token[1]) else {
            continue;
        };
        let Some(code_default) = parse::resolve_default(attrs, constants) else {
            continue;
        };
        let Some(whole) = token.get(0) else { continue };
        let end = tokens
            .get(index + 1)
            .and_then(|m| m.get(0))
            .map_or(text.len(), |m| m.start());
        for cap in marker.captures_iter(&text[whole.start()..end]) {
            let doc_default = normalize_default(&cap[1]);
            if doc_default != code_default {
                failures.insert(format!("cli.md: --{} under `gigastt {name}` documents [default: {doc_default}] but the clap default is {code_default}", &token[1]));
            }
        }
    }
    failures
}

fn normalize_default(raw: &str) -> String {
    let normalized = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    normalized
        .split(" = ")
        .next()
        .unwrap_or_default()
        .trim()
        .to_owned()
}
