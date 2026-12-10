//! Download and safely extract the exact pinned Core ML model archive.
use crate::{MODEL, MODEL_SHA, MODEL_URL};
use anyhow::{Context, Result, ensure};
use gigastt_revision_tools::{checked, sha};
use std::{
    fs::{self, File},
    path::{Component, Path, PathBuf},
    process::Command,
};

fn safe_relative(path: &Path) -> bool {
    !path.is_absolute()
        && path
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn link_inside(path: &Path, link: &Path, hard: bool) -> bool {
    if link.is_absolute() {
        return false;
    }
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let base = if hard {
        PathBuf::new()
    } else {
        parent.to_path_buf()
    };
    let joined = base.join(link);
    let mut depth = 0usize;
    for component in joined.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                let Some(next) = depth.checked_sub(1) else {
                    return false;
                };
                depth = next;
            }
            _ => return false,
        }
    }
    true
}

fn check_resolved_link(destination: &Path, path: &Path, link: &Path, hard: bool) -> Result<()> {
    let root = destination.canonicalize()?;
    let target = if hard {
        root.join(link)
    } else {
        root.join(path.parent().unwrap_or_else(|| Path::new("")))
            .join(link)
    };
    ensure!(
        crate::resolved_path(&target, 0)?.starts_with(&root),
        "model archive link escapes resolved destination"
    );
    Ok(())
}

pub fn extract(archive: &Path, destination: &Path) -> Result<()> {
    fs::create_dir(destination)?;
    let mut archive = tar::Archive::new(File::open(archive)?);
    archive.set_preserve_permissions(false);
    archive.set_preserve_ownerships(false);
    archive.set_unpack_xattrs(false);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        ensure!(
            safe_relative(&path),
            "model archive entry escapes destination"
        );
        let kind = entry.header().entry_type();
        if kind.is_symlink() || kind.is_hard_link() {
            let link = entry.link_name()?.context("missing archive link target")?;
            ensure!(
                link_inside(&path, &link, kind.is_hard_link()),
                "model archive link escapes destination"
            );
            check_resolved_link(destination, &path, &link, kind.is_hard_link())?;
        } else {
            ensure!(
                kind.is_file() || kind.is_dir(),
                "unsupported model archive entry"
            );
        }
        ensure!(
            entry.unpack_in(destination)?,
            "model archive entry escapes extraction root"
        );
    }
    Ok(())
}

fn find_packages(root: &Path, matches: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_name() == MODEL {
            matches.push(path.clone());
        }
        if entry.file_type()?.is_dir() {
            find_packages(&path, matches)?;
        }
    }
    Ok(())
}

pub fn download_model(root: &Path, temp: &Path) -> Result<PathBuf> {
    let archive = temp.join(format!("{MODEL}.tar"));
    checked(
        Command::new("curl")
            .current_dir(root)
            .args([
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "120",
                "--speed-limit",
                "1",
                "--speed-time",
                "120",
                "--output",
            ])
            .arg(&archive)
            .arg(MODEL_URL),
    )?;
    ensure!(sha(&archive)? == MODEL_SHA, "model checksum mismatch");
    let destination = temp.join("model");
    extract(&archive, &destination)?;
    let mut matches = Vec::new();
    find_packages(&destination, &mut matches)?;
    ensure!(
        matches.len() == 1,
        "expected exactly one pinned model package"
    );
    let package = matches.pop().context("missing model package")?;
    ensure!(
        package.is_dir()
            && package
                .canonicalize()?
                .starts_with(destination.canonicalize()?),
        "invalid model package"
    );
    Ok(package)
}

#[cfg(test)]
mod tests;
