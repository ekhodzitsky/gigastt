//! Read-only filesystem operations, including fd-relative no-follow traversal.
use anyhow::{Context, Result, ensure};
use rustix::{
    fd::{AsFd, OwnedFd},
    fs::{self as rx, Access, AtFlags, Dir, FileType, Mode, OFlags, Stat},
};
use serde::Serialize;
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    ffi::{OsStr, OsString},
    fs,
    io::{ErrorKind, Read},
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::{Component, Path, PathBuf},
};

use crate::Limits;

pub type Identity = (u64, u64);
pub type Reasons = BTreeSet<&'static str>;
pub type Inodes = BTreeSet<Identity>;

pub fn canonical(path: &Path) -> bool {
    fs::canonicalize(path).is_ok_and(|actual| actual.as_os_str() == path.as_os_str())
}

pub fn overlap(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// Resolve existing symlink ancestors even for a missing leaf. Never creates files.
pub fn resolve_non_strict(path: &Path) -> Result<PathBuf> {
    let mut pending: VecDeque<OsString> = path
        .components()
        .skip(1)
        .map(|part| part.as_os_str().to_owned())
        .collect();
    let mut resolved = PathBuf::from("/");
    let mut links = 0;
    while let Some(part) = pending.pop_front() {
        if part == "." {
            continue;
        }
        if part == ".." {
            resolved.pop();
            continue;
        }
        let next = resolved.join(&part);
        match fs::symlink_metadata(&next) {
            Ok(meta) if meta.file_type().is_symlink() => {
                links += 1;
                ensure!(links <= 40, "symlink resolution limit");
                prepend_link(&mut pending, &mut resolved, &fs::read_link(next)?);
            }
            Ok(_) => resolved.push(part),
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
            {
                resolved.push(part)
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(resolved)
}

fn prepend_link(pending: &mut VecDeque<OsString>, resolved: &mut PathBuf, target: &Path) {
    if target.is_absolute() {
        *resolved = PathBuf::from("/");
    }
    let parts = target
        .components()
        .filter(|part| !matches!(part, Component::RootDir));
    for component in parts.rev() {
        pending.push_front(component.as_os_str().to_owned());
    }
}

pub fn regular_bytes(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let fd = rx::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let st = rx::fstat(&fd)?;
    ensure!(
        FileType::from_raw_mode(st.st_mode) == FileType::RegularFile,
        "file is not regular"
    );
    let file = fs::File::from(fd);
    let mut data = Vec::new();
    file.take(u64::try_from(limit)?.saturating_add(1))
        .read_to_end(&mut data)?;
    ensure!(data.len() <= limit, "file exceeds read limit");
    Ok(data)
}

pub fn retained_path_verified(path: &Path) -> bool {
    if !canonical(path) {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    let access = if meta.is_file() {
        Access::READ_OK
    } else if meta.is_dir() {
        Access::READ_OK | Access::EXEC_OK
    } else {
        return false;
    };
    rx::accessat(rx::CWD, path, access, AtFlags::EACCESS).is_ok()
}

pub fn identity(meta: &fs::Metadata) -> Identity {
    (meta.dev(), meta.ino())
}

// Unix stat field widths vary by target and architecture.
pub fn stat_number(value: impl TryInto<u64>) -> Result<u64> {
    value
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid stat numeric field"))
}

fn stat_identity(st: &Stat) -> Result<Identity> {
    Ok((stat_number(st.st_dev)?, stat_number(st.st_ino)?))
}

#[derive(Default, Serialize)]
pub struct Stats {
    pub entries_observed: usize,
    pub unique_inodes_observed: usize,
    pub allocated_unique_bytes: Option<u64>,
    pub filesystem_available_bytes: Option<u64>,
    pub target_scan_complete: bool,
    pub symlinks_observed: usize,
}

#[derive(Default)]
struct Inode {
    blocks: u64,
    observed: u64,
    links: u64,
}

struct VisitEntry<'a> {
    name: &'a std::ffi::CStr,
    path: &'a Path,
    depth: usize,
}

struct Scan<'a> {
    remaining: usize,
    limits: &'a Limits,
    mountpoints: &'a BTreeSet<PathBuf>,
    device: u64,
    stats: Stats,
    inodes: HashMap<Identity, Inode>,
    reasons: Reasons,
    complete: bool,
}

fn open_dir(path: &Path) -> Result<OwnedFd> {
    Ok(rx::open(
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?)
}

impl Scan<'_> {
    fn account(&mut self, st: &Stat) -> Result<()> {
        let blocks = stat_number(st.st_blocks)?
            .checked_mul(512)
            .context("allocated byte overflow")?;
        let links = if FileType::from_raw_mode(st.st_mode) == FileType::RegularFile {
            stat_number(st.st_nlink)?
        } else {
            1
        };
        let record = self.inodes.entry(stat_identity(st)?).or_insert(Inode {
            blocks,
            observed: 0,
            links,
        });
        record.observed += 1;
        Ok(())
    }

    fn visit(&mut self, fd: &impl AsFd, depth: usize, directory: &Path) -> Result<()> {
        if depth > self.limits.max_depth {
            self.complete = false;
            return Ok(());
        }
        for entry in Dir::read_from(fd)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_bytes() == b"." || name.to_bytes() == b".." {
                continue;
            }
            if self.stats.entries_observed >= self.remaining {
                self.complete = false;
                return Ok(());
            }
            self.stats.entries_observed += 1;
            let child = directory.join(OsStr::from_bytes(name.to_bytes()));
            if self.mountpoints.contains(&child) {
                self.reasons.insert("target_contains_mount_boundary");
                self.complete = false;
                continue;
            }
            if self
                .visit_entry(
                    fd,
                    VisitEntry {
                        name,
                        path: &child,
                        depth,
                    },
                )
                .is_err()
            {
                self.complete = false;
            }
        }
        Ok(())
    }

    fn visit_entry(&mut self, fd: &impl AsFd, entry: VisitEntry<'_>) -> Result<()> {
        let st = rx::statat(fd, entry.name, AtFlags::SYMLINK_NOFOLLOW)?;
        if stat_identity(&st)?.0 != self.device {
            self.reasons.insert("target_contains_other_filesystem");
            self.complete = false;
            return Ok(());
        }
        self.account(&st)?;
        if entry.name.to_bytes() == b".git" {
            self.reasons.insert("target_contains_repository_marker");
            self.complete = false;
            return Ok(());
        }
        match FileType::from_raw_mode(st.st_mode) {
            FileType::Symlink => {
                self.stats.symlinks_observed += 1;
                self.reasons.insert("target_contains_symlink");
            }
            FileType::Directory => self.visit_child(fd, entry, &st)?,
            FileType::RegularFile => {}
            _ => {
                self.reasons.insert("target_contains_special_file");
            }
        }
        Ok(())
    }

    fn visit_child(
        &mut self,
        fd: &impl AsFd,
        entry: VisitEntry<'_>,
        observed: &Stat,
    ) -> Result<()> {
        let current = rx::openat(
            fd,
            entry.name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        if stat_identity(&rx::fstat(&current)?)? != stat_identity(observed)? {
            self.complete = false;
        } else {
            self.visit(&current, entry.depth + 1, entry.path)?;
        }
        Ok(())
    }

    fn scan_root(&mut self, path: &Path, root: Identity) -> Result<u64> {
        let fd = open_dir(path)?;
        let st = rx::fstat(&fd)?;
        if stat_identity(&st)? != root {
            self.complete = false;
        } else {
            self.account(&st)?;
            if self.remaining != 0 {
                self.visit(&fd, 0, path)?;
            } else {
                self.complete = false;
            }
        }
        let free = rx::fstatvfs(&fd)?;
        free.f_bavail
            .checked_mul(free.f_frsize)
            .context("available byte overflow")
    }

    fn finish(mut self) -> (Stats, Inodes, Reasons) {
        if !self.complete {
            self.reasons.insert("target_scan_incomplete");
        }
        if self
            .inodes
            .values()
            .any(|inode| inode.links > inode.observed)
        {
            self.reasons.insert("external_hardlink_uncertainty");
        }
        self.stats.unique_inodes_observed = self.inodes.len();
        self.stats.allocated_unique_bytes = self
            .inodes
            .values()
            .try_fold(0u64, |total, inode| total.checked_add(inode.blocks));
        if self.stats.allocated_unique_bytes.is_none() {
            self.complete = false;
            self.reasons.insert("target_scan_incomplete");
        }
        self.stats.target_scan_complete = self.complete;
        (self.stats, self.inodes.into_keys().collect(), self.reasons)
    }
}

/// Count unique inode blocks with bounded, no-follow directory reads.
pub fn scan_target(
    path: &Path,
    remaining: usize,
    limits: &Limits,
    mountpoints: &BTreeSet<PathBuf>,
) -> Result<(Stats, Inodes, Reasons)> {
    let root = identity(&fs::symlink_metadata(path)?);
    let mut scan = Scan {
        remaining,
        limits,
        mountpoints,
        device: root.0,
        stats: Stats::default(),
        inodes: HashMap::new(),
        reasons: Reasons::new(),
        complete: true,
    };
    match scan.scan_root(path, root) {
        Ok(available) => scan.stats.filesystem_available_bytes = Some(available),
        Err(_) => scan.complete = false,
    }
    Ok(scan.finish())
}
