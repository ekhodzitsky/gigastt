//! Explicit installer for released, signed GigaAM v4 CPU packs.

use anyhow::{Result, ensure};
use clap::{ArgMatches, parser::ValueSource};
use gigastt_core::model::ProgressMode;
use std::path::Path;

pub(crate) const RNNT_PACK: &str = "gigaam-v4-rnnt-fp32-cpu-v1";
const CTC_PACK: &str = "gigaam-v4-ctc-fp32-cpu-v1";
const MULTILINGUAL_FILE_PACK: &str = "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1";
const MULTILINGUAL_NATIVE_PACK: &str = "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1";
const VAD_PACK: &str = "gigaam-v4-vad-fp32-cpu-v1";

pub(crate) const PACK_IDS: [&str; 5] = [
    RNNT_PACK,
    CTC_PACK,
    MULTILINGUAL_FILE_PACK,
    MULTILINGUAL_NATIVE_PACK,
    VAD_PACK,
];

pub(crate) fn validate_options(
    args: &ArgMatches,
    progress: ProgressMode,
    offline: bool,
    pack: &str,
    archive: Option<&Path>,
    pack_index: Option<&Path>,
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
    if pack == RNNT_PACK {
        ensure!(pack_index.is_none(), "The RNNT pack uses --archive FILE");
        ensure!(
            !offline || archive.is_some(),
            "Offline mode requires --archive FILE for explicit pack installation"
        );
    } else {
        ensure!(
            archive.is_none(),
            "Supplemental packs use --pack-index FILE"
        );
        ensure!(
            !offline || pack_index.is_some(),
            "Offline mode requires --pack-index FILE for supplemental pack installation"
        );
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub(crate) fn install(
    destination: &Path,
    pack: &str,
    archive: Option<&Path>,
    pack_index: Option<&Path>,
) -> Result<()> {
    use anyhow::Context;
    use std::{fs, path, process::Command};

    const ARCHIVE_URL: &str = "https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz";
    const ARCHIVE_SHA256: &str = "7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3";
    const RNNT_SIGNATURE: &str = "gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig";
    const KEY: &str = "gigastt-release-minisign.pub";
    const RNNT_INSTALLER: &str = "package_v4_rnnt.py";
    const PROFILES_INSTALLER: &str = "package_v4_profiles.py";
    const RELEASE_URL: &str = "https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0";
    // -I omits the script directory. Only add the absolute, private staged
    // directory so the supplemental installer imports its bundled sibling.
    const RUN_BUNDLED_SCRIPT: &str = r#"import runpy, sys
from pathlib import Path
script = sys.argv.pop(1)
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"#;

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
    let work = runtime.path();
    fs::create_dir(work.join("licences"))?;
    for (name, bytes) in [
        (
            RNNT_INSTALLER,
            include_bytes!("../installer/package_v4_rnnt.py").as_slice(),
        ),
        (
            "licences/GigaAM-MIT.txt",
            include_bytes!("../installer/licences/GigaAM-MIT.txt").as_slice(),
        ),
        (
            KEY,
            include_bytes!("../installer/gigastt-release-minisign.pub").as_slice(),
        ),
    ] {
        fs::write(work.join(name), bytes).context("Could not stage bundled installer assets")?;
    }

    let mut command = Command::new("python3");
    command.args(["-I", "-B"]);
    let signature = if pack == RNNT_PACK {
        fs::write(
            work.join("gigaam-v4-rnnt-fp32-cpu-v1.json"),
            include_bytes!("../installer/gigaam-v4-rnnt-fp32-cpu-v1.json"),
        )?;
        fs::write(
            work.join(RNNT_SIGNATURE),
            include_bytes!("../installer/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig"),
        )?;

        command.arg(work.join(RNNT_INSTALLER));
        if let Some(archive) = archive {
            command
                .args(["--offline", "install", "--archive"])
                .arg(path::absolute(archive)?);
        } else {
            command.args(["download", "--url", ARCHIVE_URL]);
        }
        command.args(["--sha256", ARCHIVE_SHA256]);
        work.join(RNNT_SIGNATURE)
    } else {
        let (sha256, signature_bytes) = supplemental_index_pin(pack)?;
        let name = format!("{pack}-index.json");
        let signature = work.join(format!("{name}.minisig"));
        fs::write(&signature, signature_bytes)?;
        fs::write(
            work.join(PROFILES_INSTALLER),
            include_bytes!("../installer/package_v4_profiles.py"),
        )?;
        let catalogue = work.join("gigaam-v4-supplemental-fp32-v1");
        fs::create_dir(&catalogue)?;
        for (name, bytes) in SUPPLEMENTAL_CATALOGUE {
            fs::write(catalogue.join(name), bytes)
                .context("Could not stage bundled supplemental catalogue")?;
        }

        command
            .args(["-c", RUN_BUNDLED_SCRIPT])
            .arg(path::absolute(work.join(PROFILES_INSTALLER))?)
            .args(["--bundle", pack]);
        if let Some(index) = pack_index {
            command
                .args(["--offline", "install", "--index"])
                .arg(path::absolute(index)?);
        } else {
            command.args(["download", "--url", &format!("{RELEASE_URL}/{name}")]);
        }
        command.args(["--index-sha256", sha256]);
        signature
    };
    let status = command
        .arg("--destination")
        .arg(path::absolute(destination)?)
        .arg("--signature")
        .arg(signature)
        .arg("--public-key")
        .arg(work.join(KEY))
        .status()
        .context("Could not start the bundled pack installer")?;
    ensure!(
        status.success(),
        "Signed pack installation failed for {pack} ({status})"
    );
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
pub(crate) fn install(
    _destination: &Path,
    _pack: &str,
    _archive: Option<&Path>,
    _pack_index: Option<&Path>,
) -> Result<()> {
    anyhow::bail!("Explicit pack installation requires GNU Linux x86-64")
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
const SUPPLEMENTAL_CATALOGUE: &[(&str, &[u8])] = &[
    (
        "catalogue.json",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/catalogue.json"),
    ),
    (
        "ctc-file.toml",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ctc-file.toml"),
    ),
    (
        "ctc-native.toml",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ctc-native.toml"),
    ),
    (
        "ml-file-external-index.json",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ml-file-external-index.json"),
    ),
    (
        "ml-file.toml",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ml-file.toml"),
    ),
    (
        "ml-native-external-index.json",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ml-native-external-index.json"),
    ),
    (
        "ml-native.toml",
        include_bytes!("../installer/gigaam-v4-supplemental-fp32-v1/ml-native.toml"),
    ),
];

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
fn supplemental_index_pin(pack: &str) -> Result<(&'static str, &'static [u8])> {
    Ok(match pack {
        CTC_PACK => (
            "0a0f21cda7d42043d6c70d1a40f32117156f385c78ddf96291570b25acc13657",
            include_bytes!("../installer/gigaam-v4-ctc-fp32-cpu-v1-index.json.minisig").as_slice(),
        ),
        MULTILINGUAL_FILE_PACK => (
            "1945472b72fa885f693f33fc861e0865f909253832560179e35ede074b9e3d34",
            include_bytes!(
                "../installer/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-index.json.minisig"
            )
            .as_slice(),
        ),
        MULTILINGUAL_NATIVE_PACK => (
            "32482394c6f03afc3649ce9a82cbf3975104cfbe4d0adab8c66b00037e411b4f",
            include_bytes!(
                "../installer/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-index.json.minisig"
            )
            .as_slice(),
        ),
        VAD_PACK => (
            "aa4177d469e2ea8cc157a9b105a40d2562694bf70b64fb3899c9a45bf04d6c72",
            include_bytes!("../installer/gigaam-v4-vad-fp32-cpu-v1-index.json.minisig").as_slice(),
        ),
        _ => anyhow::bail!("Unknown supplemental pack: {pack}"),
    })
}
