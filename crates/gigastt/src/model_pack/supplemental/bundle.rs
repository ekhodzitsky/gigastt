//! Exact volume build, replay, closure verification, and atomic installation.

use super::{
    catalogue::INDEX_CAP,
    index::{Index, VolumeRow, encode_index, read_index},
    plan::Plan,
};
use crate::model_pack::{
    archive::{Sources, unpack_archive, write_archive},
    digest::{Payload, archive_digest, digest},
    download::{download_bounded, require_https},
    filesystem::{
        PreparedDestination, Verification, ensure_absent, ensure_verifier, parent, regular_reader,
        write_new,
    },
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
};

fn validate_sources(plan: &Plan, sources: &Sources) -> Result<()> {
    ensure!(
        plan.runtime.keys().eq(sources.keys()),
        "Supply every exact runtime source, and no other source"
    );
    Ok(())
}

pub fn build_bundle(plan: &Plan, sources: &Sources, output_dir: &Path) -> Result<PathBuf> {
    validate_sources(plan, sources)?;
    let destination = PreparedDestination::new(output_dir)?;
    let mut rows = Vec::new();
    for volume in &plan.volumes {
        let mut output = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(destination.staging().join(&volume.name))?;
        let (bytes, sha256) = write_archive(&mut output, &volume.members, sources)?;
        output.sync_all()?;
        rows.push(VolumeRow {
            name: volume.name.clone(),
            bytes,
            sha256,
        });
    }
    let index = encode_index(plan, rows)?;
    write_new(&destination.staging().join("index.json"), &index)?;
    write_new(
        &destination.staging().join("index.sha256"),
        format!("{}  index.json\n", digest(&index)).as_bytes(),
    )?;
    destination.publish()?;
    Ok(output_dir.join("index.json"))
}

pub fn reproduce_bundle(
    plan: &Plan,
    sources: &Sources,
    index_path: &Path,
    expected: &str,
) -> Result<Index> {
    validate_sources(plan, sources)?;
    let index = read_index(
        plan,
        index_path,
        &Verification {
            sha256: expected,
            signature: None,
        },
    )?;
    let mut rows = Vec::new();
    for volume in &plan.volumes {
        let (bytes, sha256) = write_archive(io::sink(), &volume.members, sources)?;
        rows.push(VolumeRow {
            name: volume.name.clone(),
            bytes,
            sha256,
        });
    }
    ensure!(
        rows == index.volumes,
        "Hash-only rebuild differs from original canonical archive bytes"
    );
    Ok(index)
}

pub fn install_bundle(
    plan: &Plan,
    index_path: &Path,
    destination: &Path,
    pin: &Verification<'_>,
) -> Result<PathBuf> {
    ensure_verifier(pin.signature)?;
    let index = read_index(plan, index_path, pin)?;
    let source = parent(index_path);
    validate_volume_names(plan, source)?;
    let destination = PreparedDestination::new(destination)?;
    for (row, volume) in index.volumes.iter().zip(&plan.volumes) {
        let mut stream = regular_reader(&source.join(&volume.name))?;
        ensure!(
            stream.metadata()?.len() == row.bytes && archive_digest(&mut stream)? == row.sha256,
            "Volume size or SHA-256 mismatch: {}",
            volume.name
        );
        ensure!(
            unpack_archive(&mut stream, destination.staging(), &volume.members)? == row.sha256,
            "Volume changed during extraction"
        );
    }
    verify_installed(plan, destination.staging())?;
    destination.publish()
}

fn validate_volume_names(plan: &Plan, directory: &Path) -> Result<()> {
    let expected: BTreeSet<_> = plan.volumes.iter().map(|v| v.name.clone()).collect();
    let prefix = format!("{}-part", plan.bundle);
    let mut actual = BTreeSet::new();
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with(&prefix) && name.ends_with(".tar.gz") {
            actual.insert(name.to_owned());
        }
    }
    ensure!(
        actual == expected,
        "Missing, extra or mixed-profile volume names"
    );
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub struct Installed {
    pub files: usize,
    pub bytes: u64,
}

pub fn verify_installed(plan: &Plan, directory: &Path) -> Result<Installed> {
    let mut expected = BTreeMap::new();
    for volume in &plan.volumes {
        for member in volume.members.values() {
            ensure!(
                expected
                    .insert(member.destination.as_str(), &member.payload)
                    .is_none(),
                "Duplicate pinned destination"
            );
        }
    }
    let expected_dirs = expected_dirs(&expected);
    let mut actual = BTreeSet::new();
    collect_files(directory, directory, &expected_dirs, &mut actual)?;
    ensure!(
        expected
            .keys()
            .copied()
            .eq(actual.iter().map(String::as_str)),
        "Installed regular-file closure mismatch"
    );
    let mut bytes = 0;
    for (name, entry) in &expected {
        let mut stream = regular_reader(&directory.join(name))?;
        ensure!(
            stream.metadata()?.len() == entry.size && archive_digest(&mut stream)? == entry.sha256,
            "Installed payload mismatch: {name}"
        );
        bytes += entry.size;
    }
    Ok(Installed {
        files: expected.len(),
        bytes,
    })
}

fn expected_dirs(expected: &BTreeMap<&str, &Payload>) -> BTreeSet<PathBuf> {
    expected
        .keys()
        .flat_map(|name| Path::new(name).ancestors().skip(1))
        .filter(|path| !path.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .collect()
}

fn collect_files(
    root: &Path,
    directory: &Path,
    expected_dirs: &BTreeSet<PathBuf>,
    actual: &mut BTreeSet<String>,
) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        let relative = path.strip_prefix(root)?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            actual.insert(
                relative
                    .to_str()
                    .context("Non-UTF8 installed filename")?
                    .to_owned(),
            );
        } else if kind.is_dir() && expected_dirs.contains(relative) {
            collect_files(root, &path, expected_dirs, actual)?;
        } else {
            anyhow::bail!(
                "Unexpected non-regular installed entry: {}",
                relative.display()
            );
        }
    }
    Ok(())
}

struct DownloadRequest<'a> {
    url: &'a str,
    destination: &'a Path,
    pin: &'a Verification<'a>,
}

pub fn download_bundle(
    plan: &Plan,
    url: &str,
    destination: &Path,
    pin: &Verification<'_>,
) -> Result<PathBuf> {
    download_with_fetch(
        plan,
        DownloadRequest {
            url,
            destination,
            pin,
        },
        download_bounded,
    )
}

fn download_with_fetch(
    plan: &Plan,
    request: DownloadRequest<'_>,
    fetch: impl Fn(&reqwest::Url, &Path, u64) -> Result<()>,
) -> Result<PathBuf> {
    ensure_verifier(request.pin.signature)?;
    ensure_absent(request.destination)?;
    let url = require_https(request.url)?;
    fs::create_dir_all(parent(request.destination))?;
    let work = tempfile::Builder::new()
        .prefix("gigastt-v4-profile-download-")
        .tempdir_in(parent(request.destination))?;
    let index_path = work.path().join("index.json");
    fetch(&url, &index_path, INDEX_CAP as u64)?;
    let index = read_index(plan, &index_path, request.pin)?;
    for row in &index.volumes {
        fetch(
            &url.join(&row.name)?,
            &work.path().join(&row.name),
            row.bytes,
        )?;
    }
    install_bundle(plan, &index_path, request.destination, request.pin)
}

#[cfg(test)]
mod tests;
