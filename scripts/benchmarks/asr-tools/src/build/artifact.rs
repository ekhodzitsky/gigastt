//! Validate the exact Cargo compiler artifact receipt, not a guessed binary pathname.

use crate::PROBE;
use anyhow::{Context, Result, ensure};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_encode};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};
use toml::Value as Toml;

fn manifest(path: &Path) -> Result<Toml> {
    Ok(toml::from_str(&fs::read_to_string(path)?)?)
}

fn package_version(package: &Toml, tree: &Path) -> Result<String> {
    let version = package
        .get("package")
        .and_then(|value| value.get("version"))
        .context("missing package version")?;
    if let Some(text) = version.as_str() {
        return Ok(text.to_owned());
    }
    ensure!(
        version
            == &Toml::Table(toml::map::Map::from_iter([(
                "workspace".to_owned(),
                Toml::Boolean(true)
            )])),
        "invalid ASR package version"
    );
    let workspace = manifest(&tree.join("Cargo.toml"))?;
    Ok(workspace
        .get("workspace")
        .and_then(|value| value.get("package"))
        .and_then(|value| value.get("version"))
        .and_then(Toml::as_str)
        .context("missing workspace version")?
        .to_owned())
}

fn default_features(package: &Toml) -> Result<BTreeSet<String>> {
    let features = package
        .get("features")
        .and_then(Toml::as_table)
        .context("missing features")?;
    let mut enabled = BTreeSet::from(["default".to_owned()]);
    let mut pending = vec!["default".to_owned()];
    while let Some(feature) = pending.pop() {
        let members = features
            .get(&feature)
            .and_then(Toml::as_array)
            .context("missing enabled feature")?;
        for member in members {
            let name = member.as_str().context("invalid feature")?;
            if features.contains_key(name) && enabled.insert(name.to_owned()) {
                pending.push(name.to_owned());
            }
        }
    }
    Ok(enabled)
}

/// Match pathlib.Path.as_uri for an absolute Unix package path.
pub fn file_uri(path: &Path) -> Result<String> {
    const ENCODE: &AsciiSet = &NON_ALPHANUMERIC
        .remove(b'/')
        .remove(b'-')
        .remove(b'.')
        .remove(b'_')
        .remove(b'~');
    ensure!(path.is_absolute(), "invalid ASR package URI");
    let bytes = path.as_os_str().as_encoded_bytes();
    ensure!(
        bytes.starts_with(b"/"),
        "ASR package URI requires an absolute Unix path"
    );
    Ok(format!("file://{}", percent_encode(bytes, ENCODE)))
}

fn artifact_identity(row: &Value, tree: &Path) -> Result<()> {
    let package = tree.join("crates/gigastt-core");
    let manifest = manifest(&package.join("Cargo.toml"))?;
    let version = package_version(&manifest, tree)?;
    let package_uri = file_uri(&package)?;
    let enabled = default_features(&manifest)?;
    let actual = row["features"]
        .as_array()
        .context("missing artifact features")?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .context("invalid artifact feature")
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let spec = &row["target"];
    let profile = json!({"opt_level":"3","debuginfo":0,"debug_assertions":false,"overflow_checks":false,"test":true});
    ensure!(
        row["package_id"] == format!("path+{package_uri}#{version}")
            && row["profile"] == profile
            && actual == enabled
            && row["fresh"] == false
            && spec["name"] == "asr_revision_probe"
            && spec["kind"] == json!(["test"])
            && spec["crate_types"] == json!(["bin"])
            && spec["test"] == true
            && spec["src_path"]
                .as_str()
                .is_some_and(|path| Path::new(path) == tree.join(PROBE)),
        "ASR dedicated test artifact identity differs"
    );
    Ok(())
}

/// Accept precisely one linked nonfresh dedicated test for this clean revision and role target.
pub fn dedicated_executable(artifacts: &[Value], tree: &Path, target: &Path) -> Result<PathBuf> {
    let matches = artifacts
        .iter()
        .filter(|row| {
            row["reason"] == "compiler-artifact"
                && row["executable"]
                    .as_str()
                    .is_some_and(|value| !value.is_empty())
                && row["profile"]["test"] == true
        })
        .collect::<Vec<_>>();
    let finishes = artifacts
        .iter()
        .filter(|row| row["reason"] == "build-finished")
        .collect::<Vec<_>>();
    ensure!(
        matches.len() == 1 && finishes.len() == 1 && finishes[0]["success"] == true,
        "missing/ambiguous ASR executable"
    );
    let row = matches[0];
    artifact_identity(row, tree)?;
    let executable = Path::new(
        row["executable"]
            .as_str()
            .context("missing ASR executable")?,
    )
    .canonicalize()?;
    ensure!(
        executable.is_file() && executable.starts_with(target),
        "ASR executable outside role target"
    );
    Ok(executable)
}
