//! Own detached worktrees and remove every successfully added checkout on failure.

use crate::commands;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub struct Worktrees<'a> {
    root: &'a Path,
    paths: Vec<PathBuf>,
}

impl Worktrees<'_> {
    pub fn add(&mut self, tree: &Path, revision: &str) -> Result<()> {
        let path = tree.to_str().context("invalid worktree path")?;
        commands::run(
            self.root,
            &["git", "worktree", "add", "--detach", path, revision],
        )?;
        self.paths.push(tree.to_owned());
        Ok(())
    }

    fn cleanup(&mut self) -> Result<()> {
        let mut first = None;
        for tree in self.paths.iter().rev() {
            let result = (|| {
                let path = tree.to_str().context("invalid worktree path")?;
                commands::run(self.root, &["git", "worktree", "remove", "--force", path])
            })();
            if let Err(error) = result
                && first.is_none()
            {
                first = Some(error);
            }
        }
        if let Some(error) = first {
            return Err(error);
        }
        Ok(())
    }
}

pub fn with_worktrees<T>(
    root: &Path,
    job: impl FnOnce(&mut Worktrees<'_>) -> Result<T>,
) -> Result<T> {
    let mut trees = Worktrees {
        root,
        paths: Vec::new(),
    };
    let result = job(&mut trees);
    trees.cleanup()?;
    result
}
