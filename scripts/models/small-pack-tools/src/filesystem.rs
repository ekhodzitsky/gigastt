//! Exclusive regular-file IO and atomic sibling-directory publication.
use anyhow::{Result, ensure};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

pub fn regular_reader(path: &Path) -> Result<File> {
    #[cfg(unix)]
    let file = {
        use rustix::fs::{Mode, OFlags};
        File::from(rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )?)
    };
    #[cfg(not(unix))]
    let file = File::open(path)?;
    ensure!(
        file.metadata()?.is_file(),
        "Only regular input files are accepted"
    );
    Ok(file)
}

pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub fn ensure_absent(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => anyhow::bail!("Refusing to overwrite {}", path.display()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub fn set_mode(path: &Path, mode: u32) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
        Ok(())
    }
    #[cfg(not(unix))]
    anyhow::bail!("Unix file permission semantics are required")
}

pub fn create_output(path: &Path) -> Result<File> {
    Ok(OpenOptions::new().write(true).create_new(true).open(path)?)
}

pub fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = create_output(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn empty_destination(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(
                metadata.is_dir() && fs::read_dir(path)?.next().is_none(),
                "Destination must be absent or an empty real directory"
            );
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn rename_absent(staging: &Path, destination: &Path) -> Result<()> {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, staging, CWD, destination, RenameFlags::NOREPLACE)?;
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    anyhow::bail!("Atomic no-replace directory rename is not supported on this platform")
}

pub struct Destination {
    staging: tempfile::TempDir,
    path: PathBuf,
    was_empty: bool,
}

impl Destination {
    pub fn new(path: &Path) -> Result<Self> {
        let was_empty = empty_destination(path)?;
        fs::create_dir_all(parent(path))?;
        let staging = tempfile::Builder::new()
            .prefix(".small-pack-install-")
            .tempdir_in(parent(path))?;
        set_mode(staging.path(), 0o700)?;
        Ok(Self {
            staging,
            path: path.to_owned(),
            was_empty,
        })
    }

    pub fn staging(&self) -> &Path {
        self.staging.path()
    }

    pub fn publish(self) -> Result<PathBuf> {
        set_mode(self.staging.path(), 0o755)?;
        if self.was_empty {
            // POSIX directory rename cannot replace a nonempty directory or a symlink.
            empty_destination(&self.path)?;
            fs::rename(self.staging.path(), &self.path)?;
        } else {
            rename_absent(self.staging.path(), &self.path)?;
        }
        Ok(self.path.clone())
    }
}
