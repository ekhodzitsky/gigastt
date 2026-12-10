//! Bounded Linux process, lock, and mount snapshots. Never read process arguments.
use crate::{
    Limits,
    filesystem::{Inodes, regular_bytes},
};
use anyhow::{Context, Result, ensure};
use rustix::process::geteuid;
use std::{
    collections::BTreeSet,
    fs,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        fs::MetadataExt,
    },
    path::{Component, Path, PathBuf},
};

const LOCK_BYTES: usize = 1024 * 1024;
const MOUNT_BYTES: usize = 1024 * 1024;

#[derive(Default)]
pub struct Processes {
    pub consumers: BTreeSet<usize>,
    pub uncertain: bool,
    pub scanned: usize,
}

fn observe(path: &Path, scopes: &[Vec<PathBuf>], consumers: &mut BTreeSet<usize>) -> Result<()> {
    let raw = fs::read_link(path)?;
    let bytes = raw.as_os_str().as_bytes();
    let bytes = bytes.strip_suffix(b" (deleted)").unwrap_or(bytes);
    let location = PathBuf::from(std::ffi::OsString::from_vec(bytes.to_vec()));
    if location.is_absolute() {
        for (index, paths) in scopes.iter().enumerate() {
            if paths.iter().any(|scope| location.starts_with(scope)) {
                consumers.insert(index);
            }
        }
    }
    Ok(())
}

fn scan_process(
    path: &Path,
    scopes: &[Vec<PathBuf>],
    limits: &Limits,
    report: &mut Processes,
) -> Result<()> {
    if fs::symlink_metadata(path)?.uid() != geteuid().as_raw() {
        return Ok(());
    }
    report.scanned += 1;
    for link in ["cwd", "exe"] {
        observe(&path.join(link), scopes, &mut report.consumers)?;
    }
    for (index, fd) in fs::read_dir(path.join("fd"))?.enumerate() {
        if index >= limits.max_fds_per_process {
            report.uncertain = true;
            break;
        }
        if let Err(error) = observe(&fd?.path(), scopes, &mut report.consumers) {
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
            {
                report.uncertain = true;
            } else {
                return Err(error);
            }
        }
    }
    Ok(())
}

pub fn scan_processes(proc: &Path, scopes: &[Vec<PathBuf>], limits: &Limits) -> Processes {
    let mut report = Processes::default();
    let result = scan_processes_into(proc, scopes, limits, &mut report);
    if result.is_err() {
        report.uncertain = true;
    }
    report
}

fn scan_processes_into(
    proc: &Path,
    scopes: &[Vec<PathBuf>],
    limits: &Limits,
    report: &mut Processes,
) -> Result<()> {
    let mut numeric = 0;
    let own = std::process::id().to_string();
    for entry in fs::read_dir(proc)? {
        let entry = entry?;
        let name = entry.file_name();
        let bytes = name.as_bytes();
        if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
            continue;
        }
        numeric += 1;
        if numeric > limits.max_processes {
            report.uncertain = true;
            break;
        }
        if bytes == own.as_bytes() {
            continue;
        }
        if scan_process(&entry.path(), scopes, limits, report).is_err() {
            report.uncertain = true;
        }
    }
    Ok(())
}

fn lock_inode(token: &str) -> Option<Result<(u64, u64)>> {
    let mut pieces = token.split(':');
    let (major, minor, inode) = (pieces.next()?, pieces.next()?, pieces.next()?);
    if pieces.next().is_some()
        || major.is_empty()
        || minor.is_empty()
        || inode.is_empty()
        || !major.bytes().all(|byte| byte.is_ascii_hexdigit())
        || !minor.bytes().all(|byte| byte.is_ascii_hexdigit())
        || !inode.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    Some(parse_inode(major, minor, inode))
}

fn parse_inode(major: &str, minor: &str, inode: &str) -> Result<(u64, u64)> {
    let dev = rustix::fs::makedev(
        u32::from_str_radix(major, 16)?,
        u32::from_str_radix(minor, 16)?,
    );
    Ok((crate::filesystem::stat_number(dev)?, inode.parse()?))
}

fn locks_into(proc: &Path, inode_sets: &[Inodes], active: &mut BTreeSet<usize>) -> Result<()> {
    let bytes = regular_bytes(&proc.join("locks"), LOCK_BYTES)?;
    ensure!(bytes.is_ascii(), "invalid locks record");
    let text = std::str::from_utf8(&bytes)?;
    for line in text.lines() {
        let key = line
            .split_whitespace()
            .find_map(lock_inode)
            .context("invalid lock inode")??;
        for (i, inodes) in inode_sets.iter().enumerate() {
            if inodes.contains(&key) {
                active.insert(i);
            }
        }
    }
    Ok(())
}

pub fn scan_locks(proc: &Path, inode_sets: &[Inodes]) -> (BTreeSet<usize>, bool) {
    let mut active = BTreeSet::new();
    let uncertain = locks_into(proc, inode_sets, &mut active).is_err();
    (active, uncertain)
}

fn decode_mount(raw: &[u8]) -> Result<PathBuf> {
    let mut decoded = Vec::new();
    let mut index = 0;
    while index < raw.len() {
        if raw[index] == b'\\' {
            let escape = raw
                .get(index + 1..index + 4)
                .context("invalid mountinfo escape")?;
            decoded.push(match escape {
                b"040" => b' ',
                b"011" => b'\t',
                b"012" => b'\n',
                b"134" => b'\\',
                _ => anyhow::bail!("invalid mountinfo escape"),
            });
            index += 4;
        } else {
            decoded.push(raw[index]);
            index += 1;
        }
    }
    let path = PathBuf::from(std::ffi::OsString::from_vec(decoded));
    ensure!(
        path.is_absolute() && !path.components().any(|part| part == Component::ParentDir),
        "invalid mountpoint"
    );
    Ok(path)
}

fn mountpoints(proc: &Path) -> Result<BTreeSet<PathBuf>> {
    let bytes = regular_bytes(&proc.join("self/mountinfo"), MOUNT_BYTES)?;
    let mut points = BTreeSet::new();
    for line in bytes
        .strip_suffix(b"\n")
        .unwrap_or(&bytes)
        .split(|byte| *byte == b'\n')
    {
        let fields: Vec<_> = line
            .split(|byte| byte.is_ascii_whitespace())
            .filter(|field| !field.is_empty())
            .collect();
        ensure!(
            fields.len() >= 10
                && fields[6..].contains(&b"-".as_slice())
                && fields[0].iter().all(u8::is_ascii_digit)
                && fields[1].iter().all(u8::is_ascii_digit),
            "invalid mountinfo record"
        );
        points.insert(decode_mount(fields[4])?);
    }
    ensure!(!points.is_empty(), "empty mountinfo");
    Ok(points)
}

pub fn scan_mountpoints(proc: &Path) -> (BTreeSet<PathBuf>, bool) {
    match mountpoints(proc) {
        Ok(points) => (points, false),
        Err(_) => (BTreeSet::new(), true),
    }
}
