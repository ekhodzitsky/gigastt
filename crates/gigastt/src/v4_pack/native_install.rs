//! Stage only the bundled trust assets and invoke the shared native installer.
use super::{CTC_PACK, MULTILINGUAL_FILE_PACK, MULTILINGUAL_NATIVE_PACK, RNNT_PACK, VAD_PACK};
use anyhow::{Context, Result};
use gigastt::model_pack::{
    filesystem::{Signature, Verification},
    rnnt, supplemental,
};
use std::{
    fs,
    path::{self, Path},
};

const RELEASE_URL: &str = "https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0";
const ARCHIVE_NAME: &str = "gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz";
const ARCHIVE_SHA256: &str = "7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3";
const RNNT_SIGNATURE: &str = "gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig";
const KEY: &str = "gigastt-release-minisign.pub";

fn prepare_assets() -> Result<tempfile::TempDir> {
    let runtime =
        tempfile::tempdir().context("Could not create private pack installer workspace")?;
    let work = runtime.path();
    fs::create_dir(work.join("licences"))?;
    fs::write(
        work.join("licences/GigaAM-MIT.txt"),
        include_bytes!("../../installer/licences/GigaAM-MIT.txt"),
    )?;
    fs::write(
        work.join(KEY),
        include_bytes!("../../installer/gigastt-release-minisign.pub"),
    )?;
    Ok(runtime)
}

fn signature(work: &Path, filename: &str, bytes: &[u8]) -> Result<Signature> {
    let path = work.join(filename);
    fs::write(&path, bytes)?;
    Ok(Signature {
        signature: path,
        public_key: work.join(KEY),
    })
}

fn install_rnnt(work: &Path, destination: &Path, archive: Option<&Path>) -> Result<()> {
    let catalogue = work.join(rnnt::CATALOGUE_NAME);
    fs::write(
        &catalogue,
        include_bytes!("../../installer/gigaam-v4-rnnt-fp32-cpu-v1.json"),
    )?;
    let signature = signature(
        work,
        RNNT_SIGNATURE,
        include_bytes!("../../installer/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig"),
    )?;
    let plan = rnnt::qualified_plan(&catalogue)?;
    let pin = Verification {
        sha256: ARCHIVE_SHA256,
        signature: Some(&signature),
    };
    let installed = match archive {
        Some(archive) => {
            rnnt::install_archive(&path::absolute(archive)?, destination, &plan.members, &pin)?
        }
        None => rnnt::download_bundle(
            &plan,
            &format!("{RELEASE_URL}/{ARCHIVE_NAME}"),
            destination,
            &pin,
        )?,
    };
    println!("{}", installed.display());
    Ok(())
}

fn stage_catalogue(work: &Path) -> Result<std::path::PathBuf> {
    let directory = work.join("gigaam-v4-supplemental-fp32-v1");
    fs::create_dir(&directory)?;
    for (name, bytes) in SUPPLEMENTAL_CATALOGUE {
        fs::write(directory.join(name), bytes)?;
    }
    Ok(directory)
}

fn install_supplemental(
    work: &Path,
    destination: &Path,
    pack: &str,
    index: Option<&Path>,
) -> Result<()> {
    let (sha256, signature_bytes) = supplemental_index_pin(pack)?;
    let name = format!("{pack}-index.json");
    let signature = signature(work, &format!("{name}.minisig"), signature_bytes)?;
    let plan = supplemental::catalogue_plan(pack, &stage_catalogue(work)?)?;
    let pin = Verification {
        sha256,
        signature: Some(&signature),
    };
    let installed = match index {
        Some(index) => {
            supplemental::install_bundle(&plan, &path::absolute(index)?, destination, &pin)?
        }
        None => supplemental::download_bundle(
            &plan,
            &format!("{RELEASE_URL}/{name}"),
            destination,
            &pin,
        )?,
    };
    println!("{}", installed.display());
    Ok(())
}

pub(super) fn install(
    destination: &Path,
    pack: &str,
    archive: Option<&Path>,
    pack_index: Option<&Path>,
) -> Result<()> {
    let runtime = prepare_assets()?;
    let destination = path::absolute(destination)?;
    if pack == RNNT_PACK {
        install_rnnt(runtime.path(), &destination, archive)
    } else {
        install_supplemental(runtime.path(), &destination, pack, pack_index)
    }
    .with_context(|| format!("Signed pack installation failed for {pack}"))
}

const SUPPLEMENTAL_CATALOGUE: &[(&str, &[u8])] = &[
    (
        "catalogue.json",
        include_bytes!("../../installer/gigaam-v4-supplemental-fp32-v1/catalogue.json"),
    ),
    (
        "ctc-file.toml",
        include_bytes!("../../installer/gigaam-v4-supplemental-fp32-v1/ctc-file.toml"),
    ),
    (
        "ctc-native.toml",
        include_bytes!("../../installer/gigaam-v4-supplemental-fp32-v1/ctc-native.toml"),
    ),
    (
        "ml-file-external-index.json",
        include_bytes!(
            "../../installer/gigaam-v4-supplemental-fp32-v1/ml-file-external-index.json"
        ),
    ),
    (
        "ml-file.toml",
        include_bytes!("../../installer/gigaam-v4-supplemental-fp32-v1/ml-file.toml"),
    ),
    (
        "ml-native-external-index.json",
        include_bytes!(
            "../../installer/gigaam-v4-supplemental-fp32-v1/ml-native-external-index.json"
        ),
    ),
    (
        "ml-native.toml",
        include_bytes!("../../installer/gigaam-v4-supplemental-fp32-v1/ml-native.toml"),
    ),
];

pub(super) fn supplemental_index_pin(pack: &str) -> Result<(&'static str, &'static [u8])> {
    Ok(match pack {
        CTC_PACK => (
            "0a0f21cda7d42043d6c70d1a40f32117156f385c78ddf96291570b25acc13657",
            include_bytes!("../../installer/gigaam-v4-ctc-fp32-cpu-v1-index.json.minisig")
                .as_slice(),
        ),
        MULTILINGUAL_FILE_PACK => (
            "1945472b72fa885f693f33fc861e0865f909253832560179e35ede074b9e3d34",
            include_bytes!(
                "../../installer/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-index.json.minisig"
            )
            .as_slice(),
        ),
        MULTILINGUAL_NATIVE_PACK => (
            "32482394c6f03afc3649ce9a82cbf3975104cfbe4d0adab8c66b00037e411b4f",
            include_bytes!(
                "../../installer/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-index.json.minisig"
            )
            .as_slice(),
        ),
        VAD_PACK => (
            "aa4177d469e2ea8cc157a9b105a40d2562694bf70b64fb3899c9a45bf04d6c72",
            include_bytes!("../../installer/gigaam-v4-vad-fp32-cpu-v1-index.json.minisig")
                .as_slice(),
        ),
        _ => anyhow::bail!("Unknown supplemental pack: {pack}"),
    })
}
