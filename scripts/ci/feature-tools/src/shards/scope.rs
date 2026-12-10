//! Bind every receipt to the exact source checkout, CI attempt and toolchain.

use super::receipt::{Scope, Toolchain, sha};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    path::{Path, PathBuf},
};

fn positive_env(name: &str) -> Result<u64> {
    let value = env::var(name).with_context(|| format!("invalid {name}"))?;
    ensure!(
        !value.starts_with('0')
            && !value.is_empty()
            && value.bytes().all(|byte| byte.is_ascii_digit()),
        "invalid {name}"
    );
    Ok(value.parse()?)
}

/// Reject a changed source checkout or scope that does not match the active CI run.
pub fn current_scope() -> Result<Scope> {
    let head = crate::output(&["git", "rev-parse", "HEAD"])?
        .trim()
        .to_owned();
    let tree = crate::output(&["git", "rev-parse", "HEAD^{tree}"])?
        .trim()
        .to_owned();
    ensure!(
        sha(&head, 40)
            && sha(&tree, 40)
            && env::var("GITHUB_SHA").ok().as_ref() == Some(&head)
            && crate::output(&["git", "status", "--porcelain", "--untracked-files=all"])?
                .is_empty(),
        "unexpected source checkout"
    );
    Ok(Scope {
        head,
        tree,
        repo_id: positive_env("GITHUB_REPOSITORY_ID")?,
        run: positive_env("GITHUB_RUN_ID")?,
        attempt: positive_env("GITHUB_RUN_ATTEMPT")?,
    })
}

fn executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|data| data.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    true
}

fn hack_path() -> Result<PathBuf> {
    let paths = env::var_os("PATH").context("missing PATH")?;
    env::split_paths(&paths)
        .map(|path| path.join(format!("cargo-hack{}", env::consts::EXE_SUFFIX)))
        .find(|path| executable(path))
        .context("missing native cargo-hack")
}

/// Hash the actual native Cargo Hack executable and record complete compiler versions.
pub fn toolchain() -> Result<Toolchain> {
    Ok(Toolchain {
        rustc: crate::output(&["rustc", "-vV"])?.trim().to_owned(),
        cargo: crate::output(&["cargo", "--version"])?.trim().to_owned(),
        hack: crate::output(&["cargo", "hack", "--version"])?
            .trim()
            .to_owned(),
        hack_sha256: crate::file_digest(&hack_path()?)?,
    })
}
