//! Verification receipt and fail-closed publication of the exact checked draft.

use super::{
    BENCHMARK_ASSET, MODEL_CATALOGUE_ASSET, MODEL_SUMS,
    application::{
        CHECKED_CLOSURE, Closures, Credentials, ReleaseChecks, SigningTask,
        local_application_assets,
    },
    github::{DraftApi, DraftGuard, check_draft},
    manifest::{ReleaseSource, valid_tag},
    pins::{AssetIdentity, Identities, Pins, file_pin, read_metadata, sha_value},
    strict_json,
};
use crate::model_pack::{catalogue::canonical_json, digest::digest, filesystem::write_new};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone)]
pub struct ReleaseRequest<'a> {
    pub tag: &'a str,
    pub commit: &'a str,
    pub manifest_sha256: &'a str,
    pub receipt: &'a Path,
}

impl ReleaseRequest<'_> {
    pub fn validate(&self) -> Result<()> {
        ensure!(valid_tag(self.tag), "Invalid release tag");
        ensure!(
            self.commit.len() == 40
                && self
                    .commit
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')),
            "Invalid pinned release commit"
        );
        sha_value(self.manifest_sha256)
    }
}

pub struct PublishRequest<'a> {
    pub common: ReleaseRequest<'a>,
    pub dist: &'a Path,
    pub signing: &'a Credentials,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: u32,
    tag: String,
    commit: String,
    manifest_sha256: String,
    draft_id: u64,
    assets: Identities,
    closure_checks: Closures,
}

pub fn verify_stage(
    github: &mut dyn DraftApi,
    checks: &mut dyn ReleaseChecks,
    source: &ReleaseSource,
    request: &ReleaseRequest<'_>,
) -> Result<()> {
    request.validate()?;
    checks.verify_source(source, request)?;
    github.remote_tag(request.commit)?;
    let (release, objects) = github.get()?;
    let guard = DraftGuard {
        tag: request.tag,
        prior: None,
        draft_id: None,
    };
    let assets = check_draft(&release, &objects, &source.pins, &guard)?;
    let closures = checks.verify_model_closure(github, source, &assets)?;
    github.remote_tag(request.commit)?;
    let (current, objects) = github.get()?;
    let guard = DraftGuard {
        tag: request.tag,
        prior: Some(&assets),
        draft_id: Some(release.id),
    };
    check_draft(&current, &objects, &source.pins, &guard)?;
    let receipt = Receipt {
        schema: 1,
        tag: request.tag.to_owned(),
        commit: request.commit.to_owned(),
        manifest_sha256: digest(&source.raw),
        draft_id: release.id,
        assets,
        closure_checks: closures,
    };
    write_new(
        request.receipt,
        &canonical_json(&serde_json::to_value(&receipt)?)?,
    )
}

pub fn publish_stage(
    github: &mut dyn DraftApi,
    checks: &mut dyn ReleaseChecks,
    source: &ReleaseSource,
    request: &PublishRequest<'_>,
) -> Result<()> {
    request.common.validate()?;
    checks.verify_source(source, &request.common)?;
    let (release, prior) = validated_draft(github, source, &request.common)?;
    let applications = local_application_assets(request.dist, request.common.tag)?;
    checks.verify_application_signatures(source, request.dist, &applications)?;
    let generated = generate_signatures(
        github,
        checks,
        source,
        SignRequest {
            prior: &prior,
            request,
        },
    )?;
    ensure_additions(&source.pins, &generated.pins, &applications)?;
    let mut transaction = UploadTransaction {
        release_id: release.id,
        tag: request.common.tag,
        current: source.pins.clone(),
        verified: prior,
    };
    transaction.upload(github, &generated.folder, &generated.pins)?;
    transaction.upload(github, request.dist, &applications)?;
    github.remote_tag(request.common.commit)?;
    transaction.check(github)?;
    github.publish(release.id, request.common.tag.contains('-'))
}

fn validated_draft(
    github: &mut dyn DraftApi,
    source: &ReleaseSource,
    request: &ReleaseRequest<'_>,
) -> Result<(super::Draft, Identities)> {
    let receipt = verified_receipt(source, request)?;
    github.remote_tag(request.commit)?;
    let (release, objects) = github.get()?;
    let guard = DraftGuard {
        tag: request.tag,
        prior: Some(&receipt.assets),
        draft_id: Some(receipt.draft_id),
    };
    let prior = check_draft(&release, &objects, &source.pins, &guard)?;
    ensure!(
        prior == receipt.assets,
        "Verified draft asset inventory differs"
    );
    Ok((release, prior))
}

fn verified_receipt(source: &ReleaseSource, request: &ReleaseRequest<'_>) -> Result<Receipt> {
    let receipt: Receipt = strict_json(&read_metadata(request.receipt)?)?;
    let expected = source
        .manifest
        .bundles
        .iter()
        .map(|bundle| (bundle.id().to_owned(), CHECKED_CLOSURE.to_owned()))
        .collect::<Closures>();
    ensure!(
        receipt.schema == 1
            && receipt.tag == request.tag
            && receipt.commit == request.commit
            && receipt.manifest_sha256 == digest(&source.raw)
            && receipt.closure_checks == expected,
        "Draft verification receipt does not bind source/closure"
    );
    Ok(receipt)
}

struct SignRequest<'a> {
    prior: &'a Identities,
    request: &'a PublishRequest<'a>,
}

struct Generated {
    _workspace: tempfile::TempDir,
    folder: PathBuf,
    pins: Pins,
}

fn generate_signatures(
    github: &mut dyn DraftApi,
    checks: &mut dyn ReleaseChecks,
    source: &ReleaseSource,
    request: SignRequest<'_>,
) -> Result<Generated> {
    let workspace = tempfile::Builder::new()
        .prefix("gigastt-v4-sign-")
        .tempdir()?;
    let work = workspace.path();
    let folder = work.join("generated");
    fs::create_dir(&folder)?;
    let key_path = work.join("key");
    write_key(&key_path, request.request.signing)?;
    let material = SigningMaterial {
        key_path: &key_path,
        password: &request.request.signing.password,
        tag: request.request.common.tag,
    };
    for (name, pin) in request.prior {
        let path = work.join(name);
        github.download(pin, &path)?;
        checks.sign_file(
            source,
            material.task(&path, &folder.join(format!("{name}.minisig"))),
        )?;
        fs::remove_file(path)?;
    }
    sign_metadata(checks, source, &folder, &material)?;
    fs::remove_file(key_path)?;
    let pins = generated_pins(&folder)?;
    Ok(Generated {
        _workspace: workspace,
        folder,
        pins,
    })
}

fn sign_metadata(
    checks: &mut dyn ReleaseChecks,
    source: &ReleaseSource,
    folder: &Path,
    material: &SigningMaterial<'_>,
) -> Result<()> {
    write_release_metadata(source, folder)?;
    for name in [MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET, MODEL_SUMS] {
        checks.sign_file(
            source,
            material.task(&folder.join(name), &folder.join(format!("{name}.minisig"))),
        )?;
    }
    Ok(())
}

fn generated_pins(folder: &Path) -> Result<Pins> {
    let mut pins = Pins::new();
    for entry in fs::read_dir(folder)? {
        let pin = file_pin(&entry?.path())?;
        pins.insert(pin.name.clone(), pin);
    }
    Ok(pins)
}

struct SigningMaterial<'a> {
    key_path: &'a Path,
    password: &'a str,
    tag: &'a str,
}

impl SigningMaterial<'_> {
    fn task<'a>(&'a self, path: &'a Path, destination: &'a Path) -> SigningTask<'a> {
        SigningTask {
            path,
            destination,
            key_path: self.key_path,
            password: self.password,
            tag: self.tag,
        }
    }
}

fn write_key(path: &Path, signing: &Credentials) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(signing.secret.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        Ok(())
    }
    #[cfg(not(unix))]
    anyhow::bail!("Private release signing needs Unix file mode semantics");
}

fn write_release_metadata(source: &ReleaseSource, folder: &Path) -> Result<()> {
    write_new(&folder.join(MODEL_CATALOGUE_ASSET), &source.raw)?;
    write_new(&folder.join(BENCHMARK_ASSET), &source.benchmark)?;
    let mut sums: String = source
        .pins
        .iter()
        .map(|(name, pin)| format!("{}  {name}\n", pin.sha256))
        .collect();
    for name in [MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET] {
        sums.push_str(&format!(
            "{}  {name}\n",
            file_pin(&folder.join(name))?.sha256
        ));
    }
    write_new(&folder.join(MODEL_SUMS), sums.as_bytes())
}

fn ensure_additions(pins: &Pins, additional: &Pins, applications: &Pins) -> Result<()> {
    let mut expected: BTreeSet<String> =
        pins.keys().map(|name| format!("{name}.minisig")).collect();
    for name in [MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET, MODEL_SUMS] {
        expected.insert(name.to_owned());
        expected.insert(format!("{name}.minisig"));
    }
    ensure!(
        additional.keys().eq(expected.iter())
            && pins
                .keys()
                .all(|name| !additional.contains_key(name) && !applications.contains_key(name))
            && additional
                .keys()
                .all(|name| !applications.contains_key(name)),
        "Combined asset name collision or incomplete signatures"
    );
    Ok(())
}

struct UploadTransaction<'a> {
    release_id: u64,
    tag: &'a str,
    current: Pins,
    verified: Identities,
}

impl UploadTransaction<'_> {
    fn check(&self, github: &mut dyn DraftApi) -> Result<()> {
        let (draft, objects) = github.get()?;
        let guard = DraftGuard {
            tag: self.tag,
            prior: Some(&self.verified),
            draft_id: Some(self.release_id),
        };
        check_draft(&draft, &objects, &self.current, &guard)?;
        Ok(())
    }

    fn upload(&mut self, github: &mut dyn DraftApi, folder: &Path, assets: &Pins) -> Result<()> {
        for (name, pin) in assets {
            self.check(github)?;
            let id = github.upload(self.release_id, &folder.join(name), pin)?;
            self.current.insert(name.clone(), pin.clone());
            self.verified
                .insert(name.clone(), AssetIdentity::new(id, pin));
            self.check(github)?;
        }
        Ok(())
    }
}
