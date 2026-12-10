//! Owned detached worktrees only; remove them even after failed measurements.
use crate::{ROLES, checked, git, git_command, is_commit};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

pub struct Worktrees {
    root: PathBuf,
    temp: tempfile::TempDir,
    paths: [PathBuf; 2],
    created: Vec<PathBuf>,
}

impl Worktrees {
    pub fn create(root: &Path, revisions: [&str; 2], prefix: &str) -> Result<Self> {
        ensure!(
            revisions.iter().all(|revision| is_commit(revision)),
            "expected exact comparison revisions"
        );
        let root = root.canonicalize()?;
        let temp = tempfile::Builder::new().prefix(prefix).tempdir()?;
        let directory = temp.path().canonicalize()?;
        ensure!(
            !directory.starts_with(&root),
            "disposable worktree root overlaps checkout"
        );
        let paths = ROLES.map(|role| directory.join(role));
        let mut worktrees = Self {
            root,
            temp,
            paths,
            created: Vec::new(),
        };
        for (index, revision) in revisions.into_iter().enumerate() {
            worktrees.add(index, revision)?;
        }
        Ok(worktrees)
    }

    fn add(&mut self, index: usize, revision: &str) -> Result<()> {
        let path = &self.paths[index];
        checked(
            git_command(&self.root)
                .args(["worktree", "add", "--detach"])
                .arg(path)
                .arg(revision),
        )?;
        self.created.push(path.clone());
        ensure!(
            git(path, &["rev-parse", "HEAD"])? == revision,
            "detached worktree revision differs"
        );
        let detached = git_command(path)
            .args(["symbolic-ref", "-q", "HEAD"])
            .output()?;
        ensure!(
            detached.status.code() == Some(1),
            "comparison source must be detached"
        );
        ensure!(
            git(path, &["status", "--porcelain", "--untracked-files=all"])?.is_empty(),
            "comparison source not clean"
        );
        Ok(())
    }

    pub fn sources(&self) -> [&Path; 2] {
        self.paths.each_ref().map(PathBuf::as_path)
    }

    pub fn directory(&self) -> &Path {
        self.temp.path()
    }

    fn cleanup(&mut self) -> Result<()> {
        let mut errors = Vec::new();
        let mut failed = Vec::new();
        while let Some(path) = self.created.pop() {
            let result = checked(
                git_command(&self.root)
                    .args(["worktree", "remove", "--force"])
                    .arg(&path),
            );
            if let Err(error) = result {
                errors.push(format!("{}: {error:#}", path.display()));
                failed.push(path);
            }
        }
        self.created.extend(failed.into_iter().rev());
        ensure!(
            errors.is_empty(),
            "comparison worktree cleanup failed: {}",
            errors.join("; ")
        );
        Ok(())
    }

    pub fn complete<T>(mut self, result: Result<T>) -> Result<T> {
        self.cleanup()
            .context("clean up owned comparison worktrees")?;
        result
    }
}

impl Drop for Worktrees {
    fn drop(&mut self) {
        if let Err(error) = self.cleanup() {
            eprintln!("{error:#}");
        }
    }
}
