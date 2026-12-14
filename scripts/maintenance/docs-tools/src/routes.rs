//! Check the HTTP route inventory and forbid unscoped duration limits.
use crate::{API_DOC, ASYNCAPI, CLI_DOC, Failures, OPENAPI, Strings, captures_set, read, regex};
use anyhow::Result;
use std::path::Path;

const ROUTE_SOURCES: &[&str] = &[
    "crates/gigastt/src/server/mod.rs",
    "crates/gigastt/src/server/router.rs",
    "crates/gigastt/src/server/listen.rs",
    "crates/gigastt/src/server/http/v4.rs",
    "crates/gigastt/src/server/http/v4/router.rs",
    "crates/gigastt/src/server/http/v4/service.rs",
];
const REQUIRED: &[&str] = &[
    "/health",
    "/ready",
    "/v1/models",
    "/v1/transcribe",
    "/v1/transcribe/stream",
    "/v1/admin/reload",
    "/v1/jobs",
];

/// Validate documented routes against registrations and required surfaces.
pub fn check_openapi(root: &Path) -> Result<Failures> {
    if !root.join(OPENAPI).exists() || !ROUTE_SOURCES.iter().any(|path| root.join(path).exists()) {
        return Ok(vec![
            "openapi.yaml or server route sources missing".to_owned(),
        ]);
    }
    let mut routes = server_routes(root)?;
    routes.insert("/metrics".to_owned());
    let text = read(root, OPENAPI)?;
    let paths = openapi_paths(&text);
    let mut failures = Vec::new();
    for path in paths.difference(&routes) {
        failures.push(format!("openapi.yaml: path `{path}` is not registered in the server route table (known routes include {})", known_routes(&routes)));
    }
    for required in REQUIRED {
        if !paths.contains(*required) {
            failures.push(format!("openapi.yaml: missing required path `{required}`"));
        }
    }
    if !text.contains("Opus") {
        failures.push("openapi.yaml: audio formats description must mention Opus".to_owned());
    }
    Ok(failures)
}

fn server_routes(root: &Path) -> Result<Strings> {
    let pattern = regex(r#"\.route\(\s*"([^"]+)""#);
    let mut routes = Strings::new();
    for path in ROUTE_SOURCES {
        if root.join(path).exists() {
            routes.extend(captures_set(&pattern, &read(root, path)?));
        }
    }
    Ok(routes)
}

fn openapi_paths(text: &str) -> Strings {
    let header = regex(r"^paths:\s*$");
    let end = regex(r"^[A-Za-z]");
    let path = regex(r"^  (/[^:]+):\s*$");
    let mut found = Strings::new();
    let mut in_paths = false;
    for line in text.lines() {
        if header.is_match(line) {
            in_paths = true;
            continue;
        }
        if in_paths && end.is_match(line) {
            break;
        }
        if in_paths && let Some(cap) = path.captures(line) {
            found.insert(cap[1].to_owned());
        }
    }
    found
}

fn known_routes(routes: &Strings) -> String {
    let names = routes
        .iter()
        .filter(|path| {
            path.starts_with("/v1") || matches!(path.as_str(), "/health" | "/ready" | "/metrics")
        })
        .map(|path| format!("'{path}'"))
        .collect::<Vec<_>>();
    format!("[{}]", names.join(", "))
}

/// Enforce the unlimited-by-default file transcription contract.
pub fn check_duration(root: &Path) -> Result<Failures> {
    let mut failures = Vec::new();
    for path in [OPENAPI, ASYNCAPI, API_DOC, CLI_DOC] {
        let name = path.rsplit('/').next().unwrap_or(path);
        if !root.join(path).exists() {
            failures.push(format!("{name} missing"));
            continue;
        }
        failures.extend(duration_claims(name, &read(root, path)?));
    }
    Ok(failures)
}

fn duration_claims(name: &str, source: &str) -> Failures {
    let claim = regex(
        r"(?i)(?P<label>[A-Za-z][A-Za-z /]*(?:cap|limit|duration|ceiling))\s*[:=]\s*~?\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>minutes?|mins?\b|hours?|hrs?\b|seconds?|secs?\b|[smh]\b)",
    );
    let scope = regex(
        r"(?i)whole[- ]buffer|diariz|channels=split|telephony|G\.722|max-audio-secs|MAX_AUDIO_SECS|safety ceiling",
    );
    let budget = regex(r"(?i)session|idle|drain|checkout|retry|ttl|timeout");
    let mut failures = Vec::new();
    for (index, line) in source.lines().enumerate() {
        let Some(cap) = claim.captures(line) else {
            continue;
        };
        if scope.is_match(line) || budget.is_match(line) {
            continue;
        }
        failures.push(format!("{name}:{}: unconditional duration claim '{}' = {} {}; audio length is unlimited by default — name the whole-buffer paths (diarization / channels=split / telephony) or --max-audio-secs", index+1, cap["label"].trim(), &cap["num"], &cap["unit"]));
    }
    failures
}
