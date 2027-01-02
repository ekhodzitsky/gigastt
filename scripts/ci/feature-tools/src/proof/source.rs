//! Reject any source that may observe an alias feature label.

use anyhow::{Result, ensure};
use regex::bytes::{Regex, RegexBuilder};

pub const BUILD_SCRIPTS: [(&str, &str); 5] = [
    (
        "crates/gigastt/build.rs",
        "2db7edfac071471b621200564b3e2731697b01d215706d1621226160bb42c90a",
    ),
    (
        "crates/gigastt-core/build.rs",
        "12bbfde5462e63d35183bbfbe29c3871e5348c7721c4ae18162f9718a4d8486f",
    ),
    (
        "crates/gigastt-ffi/build.rs",
        "d7d59afcb59a8ca183b17e529016df96e3b09e815a25698271bc419ec3982fb2",
    ),
    (
        "crates/gigastt-node/build.rs",
        "d49689c36359fe31c52a3f5bfcc84ce95fbf7d69d5d8180f3a8d5b80dede7839",
    ),
    (
        "crates/gigastt-quantize/build.rs",
        "830c757f297e371c2eb575c9fb4462815be2c83f106e37b18ee6a28d787226c9",
    ),
];

fn regex(pattern: &str) -> Result<Regex> {
    Ok(RegexBuilder::new(pattern).unicode(false).build()?)
}

/// Sources under separate Cargo builds are not linked by the checked workspace
/// and cannot observe its feature labels.
pub fn standalone_tool(path: &str) -> bool {
    ["scripts/", "benchmark/", "fuzz/", "sdks/", "packaging/"]
        .iter()
        .any(|prefix| path.starts_with(prefix))
}

/// Reviewed workspace sources that enumerate the environment for reasons
/// unrelated to Cargo feature labels. Exact hashes keep the exemption narrow.
pub const REVIEWED_OBSERVERS: [(&str, &str); 2] = [
    // Strip GIGASTT_* overrides from the CLI test child process.
    (
        "crates/gigastt/tests/e2e_cli.rs",
        "2ee8ce080c3d62038a20b82774583f177c85083dc4ad5b5dc777fd4593eb824f",
    ),
    (
        "crates/gigastt/src/model_pack/filesystem.rs",
        "d105ea2a549f8175b657256df71262bcc86f3aa74de5d140068ac2422573618e",
    ),
];

fn reject_tool_reference(source: &[u8], path: &str) -> Result<()> {
    // Absolute paths and parent traversal can import unchecked standalone sources.
    let pattern = regex(r#"path\s*=\s*"[^"]*feature-tools"#)?;
    ensure!(
        !pattern.is_match(source),
        "unreviewed external source path: {path}"
    );
    let local = regex(r#"path\s*=\s*"(?:[\w-]+/)*[\w-]+\.rs""#)?;
    let remaining = local.replace_all(source, b"".as_slice());
    ensure!(
        !regex(r"\#\s*\[\s*(?:cfg_attr[^\]]*?)?\bpath\s*=")?.is_match(&remaining),
        "unreviewed source path: {path}"
    );
    Ok(())
}

/// Preserve all reviewed build-script hashes and observer checks from the original proof.
pub fn check_source(path: &str, source: &[u8]) -> Result<()> {
    let mut reviewed = BUILD_SCRIPTS.iter().chain(&REVIEWED_OBSERVERS);
    if let Some((_, expected)) = reviewed.find(|(name, _)| *name == path) {
        ensure!(
            crate::digest(source) == *expected,
            "reviewed source changed: {path}"
        );
        return Ok(());
    }
    let generated = regex(r#"include!\(concat!\(env!\("OUT_DIR"\), "/onnx.rs"\)\);"#)?;
    let source = if path == "crates/gigastt-quantize/src/onnx_proto.rs" {
        generated.replace_all(source, b"".as_slice())
    } else {
        std::borrow::Cow::Borrowed(source)
    };
    ensure!(
        !regex(r"\binclude\s*!")?.is_match(&source),
        "unreviewed generated source: {path}"
    );
    reject_tool_reference(&source, path)?;
    let observer = regex(
        r#"(?i)["'](?:unlace|extended[-_]aac)["']|CARGO_(?:CFG_)?FEATURE|\bvars(?:_os)?\b|feature\s*=\s*"[^"\n]*\\"#,
    )?;
    ensure!(
        !observer.is_match(&source),
        "potential feature-label observer: {path}"
    );
    Ok(())
}
