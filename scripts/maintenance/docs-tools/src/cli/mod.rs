//! Compare clap's declarations and defaults with the public CLI contract.
mod parse;
mod scope;

use crate::allowlist::{Allowlist, exceptions};
use crate::{CLI_DOC, Failures, Strings, captures_set, difference, read, regex};
use anyhow::Result;
use std::{collections::BTreeMap, path::Path};

const SOURCES: &[&str] = &[
    "crates/gigastt/src/main.rs",
    "crates/gigastt/src/serve.rs",
    "crates/gigastt/src/serve/bind.rs",
    "crates/gigastt/src/transcribe_cmd.rs",
    "crates/gigastt/src/v4_cli.rs",
];
const ENV_SOURCE: &str = "crates/gigastt-core/src/model/download/fetch.rs";
type Definitions = BTreeMap<String, String>;

pub struct CliCheck {
    flags: Strings,
    envs: Strings,
    sections: scope::Scope,
    constants: Definitions,
    doc: String,
}

impl CliCheck {
    pub fn read(root: &Path) -> Result<Self> {
        let sources: Vec<_> = SOURCES
            .iter()
            .map(|path| read(root, path))
            .collect::<Result<_>>()?;
        let env = read(root, ENV_SOURCE)?;
        let (flags, envs) = parse::global_definitions(&sources, &env);
        let sections = scope::Scope::new(&sources);
        let constants = parse::collect_consts(&sources);
        let doc = read(root, CLI_DOC)?;
        Ok(Self {
            flags,
            envs,
            sections,
            constants,
            doc,
        })
    }

    pub fn check_flags(&self, allow: &Allowlist) -> Failures {
        let doc_flags = captures_set(&flag_tokens(), &self.doc);
        let doc_envs = captures_set(&regex(r"\b(GIGASTT_[A-Z0-9_]+)\b"), &self.doc);
        let mut failures = self.missing_tokens(&doc_flags, &doc_envs, allow);
        failures.extend(self.phantom_tokens(&doc_flags, &doc_envs, allow));
        failures
    }

    fn missing_tokens(
        &self,
        doc_flags: &Strings,
        doc_envs: &Strings,
        allow: &Allowlist,
    ) -> Failures {
        let mut failures = Vec::new();
        for flag in difference(
            &self.flags,
            doc_flags,
            &exceptions(allow, "flags-undocumented-ok"),
        ) {
            failures.push(format!(
                "cli.md: flag --{flag} (CLI sources) is not documented"
            ));
        }
        for env in difference(
            &self.envs,
            doc_envs,
            &exceptions(allow, "envs-undocumented-ok"),
        ) {
            failures.push(format!(
                "cli.md: env var {env} (CLI sources) is not documented"
            ));
        }
        failures
    }

    fn phantom_tokens(
        &self,
        doc_flags: &Strings,
        doc_envs: &Strings,
        allow: &Allowlist,
    ) -> Failures {
        let mut failures = Vec::new();
        for flag in difference(
            doc_flags,
            &self.flags,
            &exceptions(allow, "doc-flags-phantom-ok"),
        ) {
            failures.push(format!(
                "cli.md: --{flag} does not match any clap flag in CLI sources"
            ));
        }
        for env in difference(
            doc_envs,
            &self.envs,
            &exceptions(allow, "doc-envs-phantom-ok"),
        ) {
            failures.push(format!(
                "cli.md: {env} is not a GIGASTT_* env var read by CLI sources"
            ));
        }
        failures
    }

    pub fn check_sections(&self, allow: &Allowlist) -> Failures {
        let phantom = exceptions(allow, "section-flags-phantom-ok");
        let mut failures = Vec::new();
        for (name, text) in doc_sections(&self.doc) {
            let Some(allowed) = self.sections.allowed(name) else {
                failures.push(format!("cli.md: section `gigastt {name}` has no matching Commands variant in CLI sources"));
                continue;
            };
            let documented = captures_set(&flag_tokens(), text);
            for flag in difference(&documented, &allowed.keys().cloned().collect(), &phantom) {
                failures.push(format!("cli.md: --{flag} is documented under `gigastt {name}` but that subcommand has no such clap flag (wrong section or stale flag?)"));
            }
        }
        failures
    }

    pub fn check_defaults(&self) -> Failures {
        let mut failures = Strings::new();
        for (name, text) in doc_sections(&self.doc) {
            if let Some(allowed) = self.sections.allowed(name) {
                failures.extend(scope::default_mismatches(
                    name,
                    text,
                    &allowed,
                    &self.constants,
                ));
            }
        }
        failures.into_iter().collect()
    }
}

fn flag_tokens() -> regex::Regex {
    regex(r"--([a-z0-9][a-z0-9-]*)")
}

fn doc_sections(doc: &str) -> Vec<(&str, &str)> {
    let header = regex(r"(?m)^gigastt(?:[ \t]+([a-z][a-z0-9-]*))?[^\n]*$");
    let headers: Vec<_> = header.captures_iter(doc).collect();
    let mut sections = Vec::new();
    for (index, cap) in headers.iter().enumerate() {
        let Some(whole) = cap.get(0) else { continue };
        let name = cap.get(1).map(|m| m.as_str()).unwrap_or("gigastt");
        let end = headers
            .get(index + 1)
            .and_then(|m| m.get(0))
            .map_or(doc.len(), |m| m.start());
        sections.push((name, &doc[whole.start()..end]));
    }
    sections
}
