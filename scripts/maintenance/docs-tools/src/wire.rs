//! Validate documented WebSocket errors and the supported audio format surface.
use crate::allowlist::{Allowlist, exceptions};
use crate::{API_DOC, ASYNCAPI, CLI_DOC, Failures, Strings, captures_set, difference, read, regex};
use anyhow::{Result, bail};
use std::{fs, path::Path};

const WS_DIR: &str = "crates/gigastt/src/server/ws";
const AUDIO_RS: &str = "crates/gigastt-core/src/inference/audio/decode.rs";
const MARKER_BEGIN: &str = "// docs-drift: codecs";
const MARKER_END: &str = "// docs-drift: end";
const FORMATS: &[(&str, &str, &str)] = &[
    ("wav", r"WAV \(PCM", r"Supports: WAV"),
    ("wav-g711", r"G\.711 A-law / μ-law", r"G\.711 A-law/μ-law"),
    ("wav-g722", r"WAV with G\.722", r"G\.722 payloads"),
    ("wav-gsm", r"GSM 06\.10", r"GSM 06\.10"),
    ("mp3", "MP3", "MP3"),
    ("m4a", "M4A", "M4A"),
    ("ogg-vorbis", "OGG/Vorbis", "OGG/Vorbis"),
    ("ogg-opus", "OGG/Opus", "OGG/Opus"),
    ("webm-opus", "WebM/Opus", "WebM/Opus"),
    ("flac", "FLAC", "FLAC"),
    ("raw-pcmu", r"\.ulaw", r"\.ulaw"),
    ("raw-pcma", r"\.alaw", r"\.alaw"),
    ("raw-g722", r"\.g722", r"\.g722"),
];

/// Checks the three error-code inventories and intentional exceptions.
pub fn check_ws(root: &Path, allow: &Allowlist) -> Result<Failures> {
    let async_codes = asyncapi_codes(&read(root, ASYNCAPI)?);
    let api_codes = api_codes(&read(root, API_DOC)?)?;
    let directory = root.join(WS_DIR);
    if !directory.is_dir() {
        return Ok(vec![format!("{WS_DIR}/: directory missing")]);
    }
    let mut emitted = Strings::new();
    let pattern = regex(r#"\b(?:code:|(?:frame_error|abort_error)\()\s*"([a-z_]+)""#);
    collect_codes(&directory, &pattern, &mut emitted)?;
    Ok(compare_codes(&async_codes, &api_codes, &emitted, allow))
}

fn compare_codes(
    async_codes: &Strings,
    api_codes: &Strings,
    emitted: &Strings,
    allow: &Allowlist,
) -> Failures {
    let mut failures = Vec::new();
    for code in async_codes.difference(api_codes) {
        failures.push(format!(
            "asyncapi.yaml: `{code}` is missing from the docs/api.md error-code table"
        ));
    }
    for code in api_codes.difference(async_codes) {
        failures.push(format!(
            "api.md: `{code}` is missing from the docs/asyncapi.yaml enum"
        ));
    }
    for code in difference(
        emitted,
        api_codes,
        &exceptions(allow, "ws-codes-undocumented-ok"),
    ) {
        failures.push(format!(
            "ws/: `{code}` is emitted but not documented in api.md/asyncapi.yaml"
        ));
    }
    for code in difference(api_codes, emitted, &exceptions(allow, "ws-codes-doc-only")) {
        failures.push(format!(
            "api.md: `{code}` is documented but never emitted by ws/ (allowlist if REST-only)"
        ));
    }
    failures
}

fn asyncapi_codes(doc: &str) -> Strings {
    let header = regex(r"^\s+enum:\s*$");
    let item = regex(r"^\s+- ([a-z_]+)\s*$");
    let mut codes = Strings::new();
    let mut in_enum = false;
    for line in doc.lines() {
        if header.is_match(line) {
            in_enum = true;
            continue;
        }
        if in_enum {
            if let Some(cap) = item.captures(line) {
                codes.insert(cap[1].to_owned());
                continue;
            }
            break;
        }
    }
    codes
}

fn api_codes(doc: &str) -> Result<Strings> {
    let Some(header) = regex(r"(?m)^### Error codes\s*$").find(doc) else {
        bail!("docs/api.md: '### Error codes' section not found");
    };
    let section = &doc[header.end()..];
    let end = regex(r"(?m)^## ")
        .find(section)
        .map_or(section.len(), |m| m.start());
    Ok(captures_set(
        &regex(r"(?m)^\|\s*`([a-z_]+)`\s*\|"),
        &section[..end],
    ))
}

fn collect_codes(dir: &Path, pattern: &regex::Regex, codes: &mut Strings) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect_codes(&path, pattern, codes)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            codes.extend(captures_set(pattern, &fs::read_to_string(path)?));
        }
    }
    Ok(())
}

/// Compares the canonical format token table, code marker and both documentation surfaces.
pub fn check_formats(root: &Path) -> Result<Failures> {
    let src = read(root, AUDIO_RS)?;
    let Some(begin) = src.find(MARKER_BEGIN) else {
        return Ok(marker_missing());
    };
    let Some(end) = src.find(MARKER_END) else {
        return Ok(marker_missing());
    };
    if end < begin + MARKER_BEGIN.len() {
        return Ok(marker_missing());
    }
    let block = &src[begin + MARKER_BEGIN.len()..end];
    let tokens = captures_set(&regex(r"(?m)^//\s*([a-z0-9-]+)\s*$"), block);
    let canonical: Strings = FORMATS.iter().map(|entry| entry.0.to_owned()).collect();
    let mut failures = Vec::new();
    for token in canonical.difference(&tokens) {
        failures.push(format!(
            "audio.rs: `{token}` is in FORMATS but missing from the docs-drift marker block"
        ));
    }
    for token in tokens.difference(&canonical) {
        failures.push(format!(
            "audio.rs: `{token}` is in the docs-drift marker block but not in FORMATS"
        ));
    }
    let api = read(root, API_DOC)?;
    let cli = read(root, CLI_DOC)?;
    failures.extend(doc_format_mismatches(&api, &cli));
    Ok(failures)
}

fn doc_format_mismatches(api: &str, cli: &str) -> Failures {
    let mut failures = Vec::new();
    for (token, api_needle, cli_needle) in FORMATS {
        if !regex(api_needle).is_match(api) {
            failures.push(format!(
                "api.md: format `{token}` not found (needle: {})",
                repr(api_needle)
            ));
        }
        if !regex(cli_needle).is_match(cli) {
            failures.push(format!(
                "cli.md: format `{token}` not found (needle: {})",
                repr(cli_needle)
            ));
        }
    }
    failures
}

fn marker_missing() -> Failures {
    vec![format!(
        "audio.rs: '{MARKER_BEGIN}' / '{MARKER_END}' marker block not found"
    )]
}

fn repr(value: &str) -> String {
    format!("'{}'", value.replace('\\', "\\\\"))
}
