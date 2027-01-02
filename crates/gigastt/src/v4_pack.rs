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

fn reject_legacy_options(args: &ArgMatches) -> Result<()> {
    for id in [
        "model_dir",
        "model_variant",
        "model_family",
        "model_head",
        "model_precision",
        "transcript_style",
        "language_hint",
        "v4_mkl_runtime_dir",
        #[cfg(feature = "diarization-runtime")]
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
    Ok(())
}

pub(crate) fn validate_options(
    args: &ArgMatches,
    download: &crate::DownloadArgs,
    offline: bool,
) -> Result<()> {
    reject_legacy_options(args)?;
    let pack = download
        .pack
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing pack"))?;
    ensure!(
        download.progress == ProgressMode::Human,
        "Explicit pack installation requires --progress human"
    );
    let offline = offline
        || std::env::var_os("GIGASTT_OFFLINE")
            .is_some_and(|value| !value.is_empty() && value != "0");
    if pack == RNNT_PACK {
        ensure!(
            download.pack_index.is_none(),
            "The RNNT pack uses --archive FILE"
        );
        ensure!(
            !offline || download.archive.is_some(),
            "Offline mode requires --archive FILE for explicit pack installation"
        );
    } else {
        ensure!(
            download.archive.is_none(),
            "Supplemental packs use --pack-index FILE"
        );
        ensure!(
            !offline || download.pack_index.is_some(),
            "Offline mode requires --pack-index FILE for supplemental pack installation"
        );
    }
    Ok(())
}

/// Handle explicit signed pack downloads before the legacy inference CLI.
pub(crate) async fn install_if_requested(cli: &crate::Cli, matches: &ArgMatches) -> Result<bool> {
    let crate::Commands::Download(download) = &cli.command else {
        return Ok(false);
    };
    let Some(pack) = download.pack.as_deref() else {
        return Ok(false);
    };
    let args = matches
        .subcommand_matches("download")
        .ok_or_else(|| anyhow::anyhow!("missing download arguments"))?;
    let destination = download
        .destination
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--pack requires --destination PATH"))?;
    validate_options(args, download, cli.offline)?;
    install(
        destination,
        pack,
        download.archive.as_deref(),
        download.pack_index.as_deref(),
    )
    .await?;
    Ok(true)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub(crate) async fn install(
    destination: &Path,
    pack: &str,
    archive: Option<&Path>,
    pack_index: Option<&Path>,
) -> Result<()> {
    let destination = destination.to_path_buf();
    let pack = pack.to_owned();
    let archive = archive.map(Path::to_path_buf);
    let pack_index = pack_index.map(Path::to_path_buf);
    tokio::task::spawn_blocking(move || {
        native_install::install(
            &destination,
            &pack,
            archive.as_deref(),
            pack_index.as_deref(),
        )
    })
    .await?
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
pub(crate) async fn install(
    _destination: &Path,
    _pack: &str,
    _archive: Option<&Path>,
    _pack_index: Option<&Path>,
) -> Result<()> {
    anyhow::bail!("Explicit pack installation requires GNU Linux x86-64")
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod native_install;
