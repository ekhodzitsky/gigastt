//! Exact application set, detached-signature checks, and model closure verification.

use super::{
    Bundle, DraftApi, ReleaseRequest, ReleaseSource,
    manifest::supplemental_plan,
    pins::{Identities, Pins, file_pin, read_metadata},
    process::{ChildGuard, capture},
};
use crate::model_pack::{
    digest::digest,
    filesystem::{
        Signature, Verification, regular_reader, restricted_command, verify_signature, wait_success,
    },
    rnnt::{CATALOGUE_NAME, install_archive, qualified_plan},
    supplemental::{install_bundle, read_index},
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
    process::Stdio,
    time::Duration,
};

pub fn application_asset_names(tag: &str) -> BTreeSet<String> {
    let version = tag.strip_prefix('v').unwrap_or(tag);
    let targets = [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
    ];
    let mut binaries: BTreeSet<_> = targets
        .iter()
        .map(|t| format!("gigastt-{version}-{t}.tar.gz"))
        .collect();
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        binaries.insert(format!("gigastt-ffi-{version}-{target}.tar.gz"));
        binaries.insert(format!("gigastt-{version}-offline-{target}.tar.gz"));
    }
    binaries.extend([
        format!("gigastt_{version}_amd64.deb"),
        format!("gigastt-model-int8_{version}_all.deb"),
    ]);
    let mut signed = binaries.clone();
    signed.extend([
        "SHA256SUMS.txt".to_owned(),
        format!("gigastt-{version}.cdx.json"),
    ]);
    let mut names = signed.clone();
    names.extend(binaries.iter().map(|name| format!("{name}.sha256")));
    names.extend(signed.iter().map(|name| format!("{name}.minisig")));
    names
}

pub fn local_application_assets(dist: &Path, tag: &str) -> Result<Pins> {
    let expected = application_asset_names(tag);
    let mut actual = BTreeSet::new();
    for entry in fs::read_dir(dist)? {
        actual.insert(
            entry?
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("Invalid UTF-8 application asset name"))?,
        );
    }
    ensure!(
        actual == expected,
        "Incomplete or extra application asset set"
    );
    let mut pins = Pins::new();
    for name in expected {
        pins.insert(name.clone(), file_pin(&dist.join(name))?);
    }
    Ok(pins)
}

/// Signing credentials are not Debug/Clone, and never enter child environment.
pub struct Credentials {
    pub(crate) secret: String,
    pub(crate) password: String,
}

impl Credentials {
    pub fn new(secret: String, password: String) -> Result<Self> {
        ensure!(
            !secret.trim().is_empty(),
            "Production minisign key required for combined release"
        );
        Ok(Self { secret, password })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(
            std::env::var("MINISIGN_SECRET_KEY").unwrap_or_default(),
            std::env::var("MINISIGN_PASSWORD").unwrap_or_default(),
        )
    }
}

pub type Closures = BTreeMap<String, String>;
pub const CHECKED_CLOSURE: &str = "exact trusted installer closure verified";

pub struct SigningTask<'a> {
    pub path: &'a Path,
    pub destination: &'a Path,
    pub key_path: &'a Path,
    pub password: &'a str,
    pub tag: &'a str,
}

pub trait ReleaseChecks {
    fn verify_source(&mut self, source: &ReleaseSource, request: &ReleaseRequest<'_>)
    -> Result<()>;
    fn verify_model_closure(
        &mut self,
        github: &mut dyn DraftApi,
        source: &ReleaseSource,
        assets: &Identities,
    ) -> Result<Closures>;
    fn verify_application_signatures(
        &mut self,
        source: &ReleaseSource,
        dist: &Path,
        assets: &Pins,
    ) -> Result<()>;
    fn sign_file(&mut self, source: &ReleaseSource, task: SigningTask<'_>) -> Result<()>;
}

pub struct ProductionChecks;

impl ReleaseChecks for ProductionChecks {
    fn verify_source(
        &mut self,
        source: &ReleaseSource,
        request: &ReleaseRequest<'_>,
    ) -> Result<()> {
        let mut command = restricted_command("git", false)?;
        command
            .args(["rev-parse", "HEAD"])
            .current_dir(&source.root);
        let actual = capture(
            command,
            Duration::from_secs(10),
            1024,
            "Checked-out release source",
        )?;
        ensure!(
            std::str::from_utf8(&actual)?.trim() == request.commit
                && digest(&source.raw) == request.manifest_sha256,
            "Checked-out release source or source manifest identity mismatch"
        );
        Ok(())
    }

    fn verify_model_closure(
        &mut self,
        github: &mut dyn DraftApi,
        source: &ReleaseSource,
        assets: &Identities,
    ) -> Result<Closures> {
        let mut checks = Closures::new();
        for bundle in &source.manifest.bundles {
            let work = tempfile::Builder::new()
                .prefix("gigastt-v4-verify-")
                .tempdir()?;
            verify_bundle(
                github,
                source,
                bundle,
                DownloadedBundle {
                    assets,
                    work: work.path(),
                },
            )?;
            checks.insert(bundle.id().to_owned(), CHECKED_CLOSURE.to_owned());
        }
        Ok(checks)
    }

    fn verify_application_signatures(
        &mut self,
        source: &ReleaseSource,
        dist: &Path,
        assets: &Pins,
    ) -> Result<()> {
        verify_application_with(dist, assets, |path, signature| {
            verify_release_signature(source, path, signature)
        })
    }

    fn sign_file(&mut self, source: &ReleaseSource, task: SigningTask<'_>) -> Result<()> {
        sign_file(source, task)
    }
}

struct DownloadedBundle<'a> {
    assets: &'a Identities,
    work: &'a Path,
}

fn verify_bundle(
    github: &mut dyn DraftApi,
    source: &ReleaseSource,
    bundle: &Bundle,
    downloaded: DownloadedBundle<'_>,
) -> Result<()> {
    match bundle {
        Bundle::Rnnt(row) => verify_rnnt(github, source, row, downloaded),
        Bundle::Supplemental(row) => verify_supplemental(github, source, row, downloaded),
    }
}

fn verify_rnnt(
    github: &mut dyn DraftApi,
    source: &ReleaseSource,
    row: &super::RnntBundle,
    downloaded: DownloadedBundle<'_>,
) -> Result<()> {
    let archive = downloaded.work.join(&row.archive.name);
    github.download(&downloaded.assets[&row.archive.name], &archive)?;
    let plan = qualified_plan(&source.installer().join(CATALOGUE_NAME))?;
    install_archive(
        &archive,
        &downloaded.work.join("installed"),
        &plan.members,
        &Verification {
            sha256: &row.archive.sha256,
            signature: None,
        },
    )?;
    Ok(())
}

fn verify_supplemental(
    github: &mut dyn DraftApi,
    source: &ReleaseSource,
    row: &super::SupplementalBundle,
    downloaded: DownloadedBundle<'_>,
) -> Result<()> {
    for pin in std::iter::once(&row.index).chain(&row.volumes) {
        github.download(
            &downloaded.assets[&pin.name],
            &downloaded.work.join(&pin.name),
        )?;
    }
    let plan = supplemental_plan(&source.root, &row.id)?;
    let index_path = downloaded.work.join(&row.index.name);
    let verification = Verification {
        sha256: &row.index.sha256,
        signature: None,
    };
    let index = read_index(&plan, &index_path, &verification)?;
    ensure!(
        index.volumes.len() == row.volumes.len()
            && index
                .volumes
                .iter()
                .zip(&row.volumes)
                .all(|(actual, pin)| actual.name == pin.name
                    && actual.bytes == pin.bytes
                    && actual.sha256 == pin.sha256),
        "Release catalogue/index volume pins differ"
    );
    install_bundle(
        &plan,
        &index_path,
        &downloaded.work.join("installed"),
        &verification,
    )?;
    Ok(())
}

pub(crate) fn verify_application_with(
    dist: &Path,
    assets: &Pins,
    mut verify: impl FnMut(&Path, &Path) -> Result<()>,
) -> Result<()> {
    let binaries: Vec<_> = assets
        .iter()
        .filter(|(name, _)| name.ends_with(".tar.gz") || name.ends_with(".deb"))
        .collect();
    let expected: BTreeSet<_> = binaries
        .iter()
        .map(|(name, pin)| format!("{}  {name}", pin.sha256))
        .collect();
    let sums = ascii_lines(&dist.join("SHA256SUMS.txt"))?;
    ensure!(
        sums.len() == expected.len() && sums.into_iter().collect::<BTreeSet<_>>() == expected,
        "Application checksum inventory mismatch"
    );
    for (name, pin) in binaries {
        let row = format!("{}  {name}", pin.sha256);
        ensure!(
            ascii_lines(&dist.join(format!("{name}.sha256")))? == [row],
            "Application per-asset checksum mismatch"
        );
    }
    for name in assets.keys() {
        if let Some(base) = name.strip_suffix(".minisig") {
            verify(&dist.join(base), &dist.join(name))?;
        }
    }
    Ok(())
}

fn ascii_lines(path: &Path) -> Result<Vec<String>> {
    let raw = read_metadata(path)?;
    ensure!(raw.is_ascii(), "Invalid checksum encoding");
    Ok(std::str::from_utf8(&raw)?
        .lines()
        .map(str::to_owned)
        .collect())
}

fn verify_release_signature(source: &ReleaseSource, path: &Path, signature: &Path) -> Result<()> {
    let file = regular_reader(path)?;
    verify_signature(
        &file,
        &Signature {
            signature: signature.to_owned(),
            public_key: source.public_key(),
        },
    )
}

fn sign_file(source: &ReleaseSource, task: SigningTask<'_>) -> Result<()> {
    let name = task
        .path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid signing filename"))?;
    let mut command = restricted_command("minisign", false)?;
    command
        .arg("-Sm")
        .arg(task.path)
        .arg("-s")
        .arg(task.key_path)
        .arg("-x")
        .arg(task.destination)
        .arg("-c")
        .arg(format!("gigastt release {name}"))
        .arg("-t")
        .arg(format!("gigastt {name} {}", task.tag))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = ChildGuard(command.spawn()?);
    if let Some(mut stdin) = child.0.stdin.take() {
        stdin.write_all(task.password.as_bytes())?;
        stdin.write_all(b"\n")?;
    }
    wait_success(&mut child.0, Duration::from_secs(120), "Minisign signing")?;
    verify_release_signature(source, task.path, task.destination)
}

#[cfg(test)]
mod tests;
