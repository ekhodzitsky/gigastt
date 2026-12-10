//! Resolve immutable release source and workspace version from Git.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

mod combined;
mod provenance;
mod strict_json;

pub use combined::{Combined, combined_source};
pub use provenance::{Dispatch, publication};

/// Git identities always refer to concrete source objects, not working files.
pub fn git_bytes(args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new("git").args(args).output()?;
    ensure!(
        output.status.success(),
        "Git {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(output.stdout)
}

/// Read Git text output, preserving immutable source identity.
pub fn git(args: &[&str]) -> Result<String> {
    Ok(String::from_utf8(git_bytes(args)?)?.trim().to_owned())
}

#[derive(Debug)]
pub struct Source {
    pub tag: String,
    pub commit: String,
    pub version: String,
}

impl Source {
    /// A source can export only the tag, immutable commit, and workspace version.
    pub fn fields(&self) -> [(&str, &str); 3] {
        [
            ("tag", &self.tag),
            ("commit", &self.commit),
            ("version", &self.version),
        ]
    }

    /// Emit validated source identity as one append to the workflow output.
    pub fn write_outputs(&self, path: &Path) -> Result<()> {
        crate::write_outputs(path, &self.fields())
    }

    /// Base JSON fields shared by release and Android selectors.
    pub fn as_json(&self) -> Value {
        json!({"tag": self.tag, "commit": self.commit, "version": self.version})
    }
}

/// Resolve the explicitly selected tag, fetch only its object, verify version.
pub fn resolve(tag: &str) -> Result<Source> {
    let expected = crate::version_tag(tag)
        .context("expected vMAJOR.MINOR.PATCH with optional prerelease suffix")?;
    ensure!(
        expected.len() + "-cuda".len() <= 128,
        "release version exceeds Docker tag length"
    );
    git(&[
        "fetch",
        "--no-tags",
        "--depth=1",
        "origin",
        &format!("refs/tags/{tag}"),
    ])?;
    let commit = git(&["rev-parse", "--verify", "FETCH_HEAD^{commit}"])?;
    ensure!(crate::is_commit(&commit), "invalid fetched commit");
    let version = workspace_version(&commit)?;
    ensure!(
        version == expected,
        "tag {tag} disagrees with workspace version {version}"
    );
    Ok(Source {
        tag: tag.to_owned(),
        commit,
        version,
    })
}

/// Validate exact workspace version across every member at the selected commit.
pub fn workspace_version(commit: &str) -> Result<String> {
    let manifest = toml_at(commit, "Cargo.toml")?;
    let workspace = manifest.get("workspace").context("missing workspace")?;
    let version = workspace
        .get("package")
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .context("missing workspace version")?;
    let members = workspace
        .get("members")
        .and_then(toml::Value::as_array)
        .context("missing workspace members")?;
    for member in members {
        let name = member.as_str().context("invalid workspace member")?;
        let package = toml_at(commit, &format!("{name}/Cargo.toml"))?;
        let effective = package
            .get("package")
            .and_then(|p| p.get("version"))
            .context("missing crate version")?;
        let inherited = effective.as_table().is_some_and(|table| {
            table.len() == 1 && table.get("workspace") == Some(&toml::Value::Boolean(true))
        });
        ensure!(
            inherited || effective.as_str() == Some(version),
            "{name} version {effective} disagrees with crate version {version}"
        );
    }
    crate::version_tag(&format!("v{version}"))?;
    Ok(version.to_owned())
}

fn toml_at(commit: &str, path: &str) -> Result<toml::Value> {
    Ok(toml::from_str(&git(&[
        "show",
        &format!("{commit}:{path}"),
    ])?)?)
}

/// Select a tag or exact dispatch commit for Android, never publish untagged.
pub fn android(tag: &str, publish: bool, dispatch: Option<&str>) -> Result<Source> {
    if !tag.is_empty() {
        return resolve(tag);
    }
    ensure!(
        !publish,
        "Maven publication requires an explicit release tag"
    );
    let dispatch = dispatch.context("missing GITHUB_SHA")?;
    ensure!(
        crate::is_commit(dispatch),
        "untagged builds require the dispatch commit SHA"
    );
    let commit = git(&["rev-parse", "--verify", &format!("{dispatch}^{{commit}}")])?;
    let version = workspace_version(&commit)?;
    Ok(Source {
        tag: String::new(),
        commit,
        version,
    })
}
