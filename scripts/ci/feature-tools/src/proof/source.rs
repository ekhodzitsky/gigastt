//! Reject any source that may observe an alias feature label.

use anyhow::{Result, ensure};
use regex::bytes::{Regex, RegexBuilder};

pub const BUILD_SCRIPTS: [(&str, &str); 5] = [
    (
        "crates/gigastt/build.rs",
        "9201c329468877b65f18b4409cb45533b8d5d3848099e1e1c3198f2a64a8b5fa",
    ),
    (
        "crates/gigastt-core/build.rs",
        "13ed75dc40ff5e9a4848e74c5487ce5110456d614d9db588384262cae2c52d86",
    ),
    (
        "crates/gigastt-ffi/build.rs",
        "64810a353441b7a0e5b9d3ab23442658d2ebd0d612db2b190c609ea858fdec8c",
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
pub const REVIEWED_OBSERVERS: [(&str, &str); 1] = [(
    "crates/gigastt/src/model_pack/filesystem.rs",
    "8aa2684aea5f5a0fe5faac035b851c89575bb701543daec7af72de2933c3a449",
)];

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
    if let Some((_, expected)) = BUILD_SCRIPTS.iter().find(|(name, _)| *name == path) {
        ensure!(
            crate::digest(source) == *expected,
            "reviewed build script changed: {path}"
        );
        return Ok(());
    }
    if let Some((_, expected)) = REVIEWED_OBSERVERS.iter().find(|(name, _)| *name == path) {
        ensure!(
            crate::digest(source) == *expected,
            "reviewed observer changed: {path}"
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
