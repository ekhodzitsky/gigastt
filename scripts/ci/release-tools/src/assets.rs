//! List required release assets and canonicalize verified checksum sidecars.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Required asset groups, in publication order.
pub fn assets(directory: &Path, signed: bool) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for pattern in [
        "*.tar.gz",
        "*.sha256",
        "*.deb",
        "SHA256SUMS.txt",
        "*.cdx.json",
    ] {
        let mut matches = matching(directory, pattern)?;
        ensure!(
            !matches.is_empty(),
            "missing required release artifact: {pattern}"
        );
        matches.sort();
        files.extend(matches);
    }
    if signed {
        let signatures = files
            .iter()
            .filter(|path| !path.to_string_lossy().ends_with(".sha256"))
            .map(|path| suffix(path, ".minisig"))
            .collect::<Vec<_>>();
        for signature in &signatures {
            ensure!(
                signature.is_file(),
                "missing required signature: {}",
                signature.display()
            );
        }
        files.extend(signatures);
    }
    Ok(files)
}

fn matching(directory: &Path, pattern: &str) -> Result<Vec<PathBuf>> {
    let mut matches = Vec::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let selected = match pattern.strip_prefix('*') {
            Some(ending) => name.ends_with(ending),
            None => name == pattern,
        };
        if selected && path.is_file() {
            matches.push(path);
        }
    }
    Ok(matches)
}

fn suffix(path: &Path, extension: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(extension);
    PathBuf::from(name)
}

/// Exact application archive inventory for combined releases.
pub fn binary_names(tag: &str) -> Result<Vec<String>> {
    let version = crate::version_tag(tag)?;
    let mut names = Vec::new();
    for target in [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
    ] {
        names.push(format!("gigastt-{version}-{target}.tar.gz"));
    }
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        names.push(format!("gigastt-ffi-{version}-{target}.tar.gz"));
        names.push(format!("gigastt-{version}-offline-{target}.tar.gz"));
    }
    names.push(format!("gigastt_{version}_amd64.deb"));
    names.push(format!("gigastt-model-int8_{version}_all.deb"));
    names.sort();
    Ok(names)
}

fn regular_reader(path: &Path) -> Result<File> {
    ensure!(
        fs::symlink_metadata(path)?.is_file(),
        "Only regular input files are accepted"
    );
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let stream = options.open(path)?;
    ensure!(
        stream.metadata()?.is_file(),
        "Only regular input files are accepted"
    );
    Ok(stream)
}

fn digest(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut regular_reader(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn inventory(directory: &Path, names: &[String]) -> Result<()> {
    ensure!(
        fs::symlink_metadata(directory)?.is_dir(),
        "application directory must be a real directory"
    );
    let expected: BTreeSet<_> = names
        .iter()
        .flat_map(|name| [name.clone(), format!("{name}.sha256")])
        .collect();
    let mut actual = BTreeSet::new();
    for entry in fs::read_dir(directory)? {
        let name = entry?
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("non-UTF8 asset name"))?;
        actual.insert(name);
    }
    ensure!(
        actual == expected,
        "incomplete or extra application archive/checksum set"
    );
    Ok(())
}

fn canonical_sidecar(directory: &Path, name: &str) -> Result<Option<(String, Vec<u8>)>> {
    let hash = digest(&directory.join(name))?;
    let canonical = format!("{hash}  {name}\n").into_bytes();
    let sidecar = format!("{name}.sha256");
    let mut raw = Vec::new();
    regular_reader(&directory.join(&sidecar))?
        .take((canonical.len() + 2) as u64)
        .read_to_end(&mut raw)?;
    let mut valid = false;
    for marker in ["  ", " *"] {
        for ending in ["\n", "\r\n"] {
            valid |= raw == format!("{hash}{marker}{name}{ending}").as_bytes();
        }
    }
    ensure!(valid, "invalid application checksum: {sidecar}");
    Ok((raw != canonical).then_some((sidecar, canonical)))
}

/// Verify the complete inventory before replacing any noncanonical sidecar.
pub fn normalize(directory: &Path, tag: &str) -> Result<()> {
    let names = binary_names(tag)?;
    inventory(directory, &names)?;
    let mut replacements = Vec::new();
    for name in &names {
        if let Some(replacement) = canonical_sidecar(directory, name)? {
            replacements.push(replacement);
        }
    }
    if replacements.is_empty() {
        return Ok(());
    }
    let staging = tempfile::tempdir_in(directory)?;
    for (name, bytes) in &replacements {
        fs::write(staging.path().join(name), bytes)?;
    }
    for (name, _) in &replacements {
        fs::rename(staging.path().join(name), directory.join(name))?;
    }
    Ok(())
}
