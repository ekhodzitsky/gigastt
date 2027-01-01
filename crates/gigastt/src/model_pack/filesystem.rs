//! Private staging, non-following regular inputs, and atomic no-replace publication.

use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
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
    anyhow::bail!("Regular model-pack inputs require supported Unix file semantics");
    #[cfg(unix)]
    {
        ensure!(
            file.metadata()?.is_file(),
            "Only regular input files are accepted"
        );
        Ok(file)
    }
}

pub fn ensure_absent(destination: &Path) -> Result<()> {
    match fs::symlink_metadata(destination) {
        Ok(_) => anyhow::bail!("Destination already exists: {}", destination.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}

pub fn publish_noreplace(staging: &Path, destination: &Path) -> Result<()> {
    // Linux uses RENAME_NOREPLACE; Darwin uses its equivalent RENAME_EXCL.
    // No platform may fall back to clobbering rename.
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, staging, CWD, destination, RenameFlags::NOREPLACE)?;
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    anyhow::bail!("Atomic no-replace install needs supported filesystem semantics");
}

pub fn set_mode(path: &Path, mode: u32) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
        Ok(())
    }
    #[cfg(not(unix))]
    anyhow::bail!("Unix mode semantics are required");
}

pub struct PreparedDestination {
    _workspace: tempfile::TempDir,
    staging: PathBuf,
    destination: PathBuf,
}

impl PreparedDestination {
    pub fn new(destination: &Path) -> Result<Self> {
        ensure_absent(destination)?;
        let parent = parent(destination);
        fs::create_dir_all(parent)?;
        let prefix = format!(
            ".{}.",
            destination
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        );
        let workspace = tempfile::Builder::new()
            .prefix(&prefix)
            .tempdir_in(parent)?;
        let staging = workspace.path().join("complete");
        fs::create_dir(&staging)?;
        set_mode(&staging, 0o700)?;
        Ok(Self {
            _workspace: workspace,
            staging,
            destination: destination.to_owned(),
        })
    }

    pub fn staging(&self) -> &Path {
        &self.staging
    }

    pub fn publish(self) -> Result<PathBuf> {
        set_mode(&self.staging, 0o755)?;
        publish_noreplace(&self.staging, &self.destination)?;
        Ok(self.destination.clone())
    }
}

#[derive(Clone, Debug)]
pub struct Signature {
    pub signature: PathBuf,
    pub public_key: PathBuf,
}

impl Signature {
    pub fn paired(signature: Option<PathBuf>, public_key: Option<PathBuf>) -> Result<Option<Self>> {
        match (signature, public_key) {
            (Some(signature), Some(public_key)) => Ok(Some(Self {
                signature,
                public_key,
            })),
            (None, None) => Ok(None),
            _ => anyhow::bail!(
                "Both signature and trusted public key are required for minisign verification"
            ),
        }
    }
}

/// Resolve availability before a signed network operation can start.
pub fn ensure_verifier(signature: Option<&Signature>) -> Result<()> {
    if signature.is_none() {
        return Ok(());
    }
    let path =
        std::env::var_os("PATH").context("Install minisign and make it available on PATH")?;
    let available = std::env::split_paths(&path).any(|folder| executable(&folder.join("minisign")));
    ensure!(
        available,
        "Install minisign and make it available on PATH to verify the release signature"
    );
    Ok(())
}

fn executable(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    metadata.is_file()
}

pub fn verify_signature(source: &File, signature: &Signature) -> Result<()> {
    // Pass a clone of the already-open verified regular input as child fd 0.
    // Minisign opens that descriptor, never an independently looked-up input path.
    let descriptor = if cfg!(target_os = "linux") {
        "/proc/self/fd/0"
    } else {
        "/dev/fd/0"
    };
    let mut child = restricted_command("minisign", false)?
        .args(["-H", "-Vm", descriptor, "-x"])
        .arg(std::path::absolute(&signature.signature)?)
        .arg("-p")
        .arg(std::path::absolute(&signature.public_key)?)
        .arg("-q")
        .stdin(Stdio::from(source.try_clone()?))
        .spawn()
        .context("Could not start minisign")?;
    wait_success(&mut child, Duration::from_secs(90), "Minisign verification")
}

/// Release credentials never flow into child processes except the explicitly
/// requested GitHub token for a network command.
pub fn restricted_command(program: &str, network: bool) -> Result<Command> {
    let mut command = Command::new(program);
    command.env_clear();
    for (name, value) in std::env::vars_os() {
        let blocked = ["MINISIGN_", "GITHUB_TOKEN", "GH_TOKEN"]
            .iter()
            .any(|prefix| name.to_string_lossy().starts_with(prefix));
        if !blocked {
            command.env(name, value);
        }
    }
    if network {
        command.env(
            "GH_TOKEN",
            std::env::var_os("GH_TOKEN").context("GH_TOKEN required")?,
        );
    }
    Ok(command)
}

pub fn wait_success(child: &mut std::process::Child, timeout: Duration, label: &str) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "{label} failed ({status})");
            return Ok(());
        }
        if Instant::now() >= deadline {
            // Reap even if the process exited just before kill. Preserve the timeout.
            drop(child.kill());
            drop(child.wait());
            anyhow::bail!("{label} timed out");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub struct Verification<'a> {
    pub sha256: &'a str,
    pub signature: Option<&'a Signature>,
}
