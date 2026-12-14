//! Verify the exact ORT distribution and attest physical linker inputs.

use crate::{
    ProofError, Result, Role,
    commands::{COMMAND_TIMEOUT, Context, file_digest},
    require,
};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

const ORT_ARCHIVE: &str = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678";
const ORT_STATIC: &str = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493";
const ORT_URL: &str =
    "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2";
const PACKAGE: &str = "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15";

/// Require exactly one build-script receipt specifying the expected static native archive.
pub fn verify_link_rows(body: &str, library: &Path) -> Result<()> {
    let parent = library
        .parent()
        .and_then(Path::to_str)
        .ok_or_else(crate::missing)?;
    let expected = format!("native={parent}");
    let mut rows = Vec::<Value>::new();
    for line in body.lines().filter(|line| line.starts_with('{')) {
        let row: Value = serde_json::from_str(line)?;
        if row["reason"] == "build-script-executed" && row["package_id"] == PACKAGE {
            rows.push(row);
        }
    }
    require(
        rows.len() == 1
            && rows[0]["linked_paths"] == serde_json::json!([expected])
            && rows[0]["linked_libs"] == serde_json::json!(["stdc++", "static=onnxruntime"]),
        "physical build does not attest the expected native ORT archive",
    )
}

fn verify_physical_links(context: &Context, role: Role, library: &Path) -> Result<()> {
    let roots: &[&str] = match role {
        Role::Bench => &["target/criterion", "target/tokenizer-paired"],
        Role::Decode | Role::Mel | Role::Resample | Role::Transcript => &["target/criterion"],
        Role::Tokenizer => &["target/tokenizer-paired"],
        Role::Speaker => &["target/speaker-revisions"],
        Role::Asr | Role::Rnnt | Role::E2eRnnt => &["target/asr-revisions"],
    };
    for root in roots {
        for side in ["base", "candidate"] {
            let path = context.root.join(root).join(format!("{side}-build.jsonl"));
            verify_link_rows(&fs::read_to_string(path)?, library)?;
        }
    }
    Ok(())
}

fn verify_archive_download(context: &Context) -> Result<()> {
    let directory = tempfile::tempdir()?;
    let archive = directory.path().join("ort.archive");
    let destination = archive
        .to_str()
        .ok_or(ProofError::Unavailable("ValueError"))?;
    context.command(
        &[
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--max-time",
            "35",
            "--max-filesize",
            "12000000",
            "--output",
            destination,
            ORT_URL,
        ],
        COMMAND_TIMEOUT,
    )?;
    require(
        file_digest(&archive)? == ORT_ARCHIVE,
        "pinned native archive differs",
    )
}

pub(super) fn native_ort(context: &Context, role: Role, record: bool) -> Result<String> {
    let env = &context.environment;
    require(
        !env.keys().any(|key| key.starts_with("ORT_"))
            && !env.contains_key("DOCS_RS")
            && !env.contains_key("CARGO_NET_OFFLINE"),
        "custom ORT build environment",
    )?;
    let (status, _) = context.raw(
        &["pkg-config", "--exists", "libonnxruntime"],
        Duration::from_secs(10),
    )?;
    require(
        status.code() == Some(1),
        "alternate or unknown native ORT provider",
    )?;
    let cache = env
        .get("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or(context.home()?.join(".cache"));
    let file = cache
        .join("ort.pyke.io/dfbin/x86_64-unknown-linux-gnu")
        .join(ORT_ARCHIVE)
        .join("libonnxruntime.a");
    if file.is_file() {
        require(file_digest(&file)? == ORT_STATIC, "native ORT hash differs")?;
        if record {
            verify_physical_links(context, role, &file)?;
        }
    } else if record {
        require(false, "physical native ORT artifact unavailable")?;
    } else {
        verify_archive_download(context)?;
    }
    Ok(ORT_STATIC.to_owned())
}

#[cfg(test)]
mod tests;
