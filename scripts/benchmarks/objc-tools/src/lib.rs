//! Required Core ML comparison and separate diagnostic cached-load pilot.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Component, Path, PathBuf},
    process::Command,
};

pub mod cached_driver;
pub mod gate;
pub mod native;
pub mod pilot;

pub const MODEL: &str = "gigaam_v3_encoder_768.mlpackage";
pub const MODEL_SHA: &str = "111bd2722c46d41c0984e246752782f05892017990f50837ee6342b0dc41b5be";
pub const MODEL_URL: &str = "https://github.com/ekhodzitsky/gigastt/releases/download/ane-v3-2026-06-24/gigaam_v3_encoder_768.mlpackage.tar";
pub const ROLES: [&str; 2] = ["base", "candidate"];
pub const MODES: [&str; 2] = ["cpu", "cpu_and_ne"];

pub fn repository_root() -> Result<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .context("missing repository root")
}

pub fn run_text(root: &Path, args: &[&str]) -> Result<String> {
    let (program, args) = args.split_first().context("missing command")?;
    let output = Command::new(program)
        .current_dir(root)
        .args(args)
        .output()?;
    ensure!(
        output.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8(output.stdout)?)
}

pub fn require_model_host(version: &str) -> Result<()> {
    let valid = version
        .split('.')
        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()));
    let major = version
        .split('.')
        .next()
        .and_then(|part| part.parse::<u32>().ok());
    ensure!(
        valid && major.is_some_and(|major| major >= 15),
        "Pinned CoreML8 encoder requires macOS 15 or newer; got {version}"
    );
    Ok(())
}

pub fn check_host(root: &Path) -> Result<()> {
    ensure!(
        cfg!(target_os = "macos"),
        "Core ML comparison requires macOS"
    );
    require_model_host(run_text(root, &["sw_vers", "-productVersion"])?.trim())
}

pub fn revisions(root: &Path, base: &str) -> Result<[String; 2]> {
    use gigastt_revision_tools::{checked, git_command, immutable_revision, is_commit};
    ensure!(is_commit(base), "immutable base SHA required");
    let base = immutable_revision(root, base)?;
    let candidate = immutable_revision(root, "HEAD")?;
    ensure!(base != candidate, "base must differ from candidate");
    checked(git_command(root).args(["merge-base", "--is-ancestor", &base, &candidate]))?;
    Ok([base, candidate])
}

pub fn host_receipt(root: &Path, revisions: &[String; 2], harness_sha: &str) -> Result<Value> {
    Ok(
        json!({"base_revision":revisions[0],"candidate_revision":revisions[1],"model_sha256":MODEL_SHA,
        "harness_sha256":harness_sha,
        "rustc":run_text(root,&["rustc","-Vv"])?,"macos":run_text(root,&["sw_vers"])?,
        "machine":run_text(root,&["uname","-m"])?.trim(),
        "compute_units_note":"Requested policies; physical ANE use is not asserted."}),
    )
}

pub fn timing(value: &Value) -> Result<f64> {
    let value = value.as_f64().context("invalid timing")?;
    ensure!(value.is_finite() && value > 0.0, "invalid timing");
    Ok(value)
}

pub fn median(values: &[f64]) -> Result<f64> {
    ensure!(
        !values.is_empty() && values.iter().all(|x| x.is_finite()),
        "invalid sample values"
    );
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    Ok(if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    })
}

pub fn valid_sha(value: &Value) -> bool {
    value.as_str().is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

pub fn finish(result: Result<()>) {
    if let Err(error) = result {
        eprintln!("Objective-C comparison failed: {error:#}");
        std::process::exit(1);
    }
}

pub(crate) fn resolved_path(path: &Path, depth: usize) -> Result<PathBuf> {
    ensure!(depth < 64 && path.is_absolute(), "invalid cache link chain");
    let mut resolved = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::Prefix(_) => resolved.push(component.as_os_str()),
            Component::Normal(name) => {
                resolved.push(name);
                if resolved.is_symlink() {
                    let link = fs::read_link(&resolved)?;
                    let parent = resolved.parent().context("missing symlink parent")?;
                    let target = if link.is_absolute() {
                        link
                    } else {
                        parent.join(link)
                    };
                    resolved = resolved_path(&target, depth + 1)?;
                }
            }
        }
    }
    Ok(resolved)
}
