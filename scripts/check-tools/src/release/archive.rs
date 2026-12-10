//! Extract only two required regular members into a caller-owned temporary directory.

use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read},
    path::{Path, PathBuf},
};
use tar::{Archive, Entry};

/// Extract the executable and verify its embedded third-party license.
pub fn extract_binary(archive: &Path, root: &Path, expected_license: &Path) -> Result<PathBuf> {
    let mut pack = Archive::new(GzDecoder::new(File::open(archive)?));
    let target = root.join("gigastt");
    let expected = fs::read(expected_license)?;
    let mut binary_seen = false;
    let mut notice_seen = false;
    for entry in pack.entries()? {
        let mut member = entry?;
        let name = member.path_bytes();
        let name = name.strip_prefix(b"./").unwrap_or(&name);
        match name {
            b"gigastt" => {
                ensure!(
                    !binary_seen && member.header().entry_type().is_file(),
                    "Duplicate/nonregular required packaged member"
                );
                binary_seen = true;
                extract_executable(&mut member, &target)?;
            }
            b"LICENSE-GigaAM-frontend" => {
                ensure!(
                    !notice_seen && member.header().entry_type().is_file(),
                    "Duplicate/nonregular required packaged member"
                );
                notice_seen = true;
                verify_notice(&mut member, &expected)?;
            }
            _ => {}
        }
    }
    ensure!(
        binary_seen && notice_seen,
        "Packaged binary or embedded coefficient MIT notice missing"
    );
    println!("Packaged binary SHA-256: {}", crate::file_digest(&target)?);
    Ok(target)
}

fn verify_notice(member: &mut impl Read, expected: &[u8]) -> Result<()> {
    let mut notice = Vec::new();
    member
        .take(expected.len() as u64 + 1)
        .read_to_end(&mut notice)?;
    ensure!(
        notice == expected,
        "Packaged coefficient MIT notice differs"
    );
    Ok(())
}

fn extract_executable<R: Read>(member: &mut Entry<'_, R>, target: &Path) -> Result<()> {
    let size = member.size();
    ensure!(
        size > 0 && size <= 512 * 1024 * 1024,
        "Invalid packaged binary size"
    );
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    let copied = io::copy(member, &mut output)?;
    ensure!(copied == size, "Invalid packaged binary size");
    set_executable(target).context("make extracted application executable")
}

#[cfg(unix)]
fn set_executable(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> io::Result<()> {
    Ok(())
}
