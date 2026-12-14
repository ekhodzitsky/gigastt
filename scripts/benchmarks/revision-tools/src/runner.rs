//! One fresh Cargo target per comparison side on ephemeral hosted runners.
//! The native archiver hashes the assembly directory into member names, so
//! paths must be stable across jobs. A previous job's target is never accepted.
use crate::{ROLES, is_commit};
use anyhow::{Context, Result, ensure};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

struct Target {
    path: PathBuf,
    stamp: String,
}

impl Target {
    fn new(root: &Path, side: &str, revision: &str, attempt: &str) -> Result<Self> {
        ensure!(
            ROLES.contains(&side) && is_commit(revision),
            "invalid build identity"
        );
        Ok(Self {
            path: root.canonicalize()?.join(format!("gigastt-build-{side}")),
            stamp: format!("{attempt}\n{side}\n{revision}\n"),
        })
    }

    fn create(&self) -> Result<()> {
        fs::create_dir(&self.path).context("comparison requires a new role directory")?;
        fs::write(self.path.join("revision"), &self.stamp)?;
        self.verify()
    }

    fn verify(&self) -> Result<()> {
        let marker = self.path.join("revision");
        ensure!(
            marker.canonicalize()? == marker && fs::read_to_string(marker)? == self.stamp,
            "comparison target differs from the requested role, revision or attempt"
        );
        Ok(())
    }
}

fn hosted(side: &str, revision: &str) -> Result<Option<Target>> {
    if env::var_os("GIGASTT_CI_BUILD_TARGETS").is_none() {
        return Ok(None);
    }
    let expected = if side == "base" {
        "BASE_SHA"
    } else {
        "GITHUB_SHA"
    };
    ensure!(
        env::var("GITHUB_ACTIONS")? == "true" && env::var(expected)? == revision,
        "unexpected hosted comparison revision"
    );
    let root = PathBuf::from(env::var("RUNNER_TEMP")?);
    ensure!(
        root.is_absolute(),
        "expected an absolute runner temporary directory"
    );
    let attempt = format!(
        "{}:{}",
        env::var("GITHUB_RUN_ID")?,
        env::var("GITHUB_RUN_ATTEMPT")?
    );
    Ok(Some(Target::new(&root, side, revision, &attempt)?))
}

/// Reserve a new role directory. Local invocations retain SHA-based paths.
pub fn reserve(side: &str, revision: &str) -> Result<Option<PathBuf>> {
    let Some(target) = hosted(side, revision)? else {
        return Ok(None);
    };
    target.create()?;
    Ok(Some(target.path))
}

/// Recheck the binding when validating a linked binary or measurement.
pub fn expected(side: &str, revision: &str) -> Result<Option<PathBuf>> {
    let Some(target) = hosted(side, revision)? else {
        return Ok(None);
    };
    target.verify()?;
    Ok(Some(target.path))
}

#[cfg(test)]
mod tests;
