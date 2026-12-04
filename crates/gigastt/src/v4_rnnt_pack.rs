//! Explicit installer for the released, signed GigaAM v4 RNNT CPU pack.

use anyhow::{Result, ensure};
use clap::{ArgMatches, parser::ValueSource};
use gigastt_core::model::ProgressMode;
use std::path::Path;

pub(crate) const PACK_ID: &str = "gigaam-v4-rnnt-fp32-cpu-v1";

pub(crate) fn validate_options(
    args: &ArgMatches,
    progress: ProgressMode,
    offline: bool,
    archive: Option<&Path>,
) -> Result<()> {
    for id in [
        "model_dir",
        "model_variant",
        "model_family",
        "model_head",
        "model_precision",
        "transcript_style",
        "language_hint",
        "v4_mkl_runtime_dir",
        #[cfg(feature = "diarization")]
        "skip_diarization",
        #[cfg(feature = "ane")]
        "ane",
    ] {
        ensure!(
            !matches!(
                args.value_source(id),
                Some(ValueSource::CommandLine | ValueSource::EnvVariable)
            ),
            "Explicit pack installation does not accept --{}",
            id.replace('_', "-")
        );
    }
    ensure!(
        progress == ProgressMode::Human,
        "Explicit pack installation requires --progress human"
    );
    let offline = offline
        || std::env::var_os("GIGASTT_OFFLINE")
            .is_some_and(|value| !value.is_empty() && value != "0");
    ensure!(
        !offline || archive.is_some(),
        "Offline mode requires --archive FILE for explicit pack installation"
    );
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub(crate) fn install(destination: &Path, archive: Option<&Path>) -> Result<()> {
    use anyhow::Context;
    use std::{fs, path, process::Command};

    const ARCHIVE_URL: &str = "https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz";
    const ARCHIVE_SHA256: &str = "7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3";
    const SIGNATURE: &str = "gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig";
    const KEY: &str = "gigastt-release-minisign.pub";
    const INSTALLER: &str = "package_v4_rnnt.py";

    let version = Command::new("python3")
        .args([
            "-I",
            "-c",
            "import sys; sys.exit(sys.version_info < (3, 11))",
        ])
        .status()
        .context("Install Python 3.11 or later and make python3 available on PATH")?;
    ensure!(
        version.success(),
        "Explicit pack installation requires Python 3.11 or later"
    );

    let runtime =
        tempfile::tempdir().context("Could not create private pack installer workspace")?;
    fs::create_dir(runtime.path().join("licences"))?;
    for (name, bytes) in [
        (
            INSTALLER,
            include_bytes!("../installer/package_v4_rnnt.py").as_slice(),
        ),
        (
            "gigaam-v4-rnnt-fp32-cpu-v1.json",
            include_bytes!("../installer/gigaam-v4-rnnt-fp32-cpu-v1.json").as_slice(),
        ),
        (
            "licences/GigaAM-MIT.txt",
            include_bytes!("../installer/licences/GigaAM-MIT.txt").as_slice(),
        ),
        (
            KEY,
            include_bytes!("../installer/gigastt-release-minisign.pub").as_slice(),
        ),
        (
            SIGNATURE,
            include_bytes!("../installer/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig")
                .as_slice(),
        ),
    ] {
        fs::write(runtime.path().join(name), bytes)
            .context("Could not stage bundled installer assets")?;
    }

    let mut command = Command::new("python3");
    command.arg("-I").arg(runtime.path().join(INSTALLER));
    if let Some(archive) = archive {
        command
            .args(["--offline", "install", "--archive"])
            .arg(path::absolute(archive)?);
    } else {
        command.args(["download", "--url", ARCHIVE_URL]);
    }
    let status = command
        .args(["--sha256", ARCHIVE_SHA256, "--destination"])
        .arg(path::absolute(destination)?)
        .arg("--signature")
        .arg(runtime.path().join(SIGNATURE))
        .arg("--public-key")
        .arg(runtime.path().join(KEY))
        .status()
        .context("Could not start the bundled pack installer")?;
    ensure!(
        status.success(),
        "Signed RNNT pack installation failed ({status})"
    );
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
pub(crate) fn install(_destination: &Path, _archive: Option<&Path>) -> Result<()> {
    anyhow::bail!("Explicit RNNT pack installation requires GNU Linux x86-64")
}
