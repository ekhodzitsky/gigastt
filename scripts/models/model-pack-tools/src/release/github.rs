//! Exact draft identity checks and explicitly constrained GitHub API operations.

use super::{
    MAX_METADATA_BYTES,
    manifest::valid_tag,
    pins::{AssetIdentity, AssetPin, Identities, Pins, pin_open_file},
    process::{ChildGuard, capture},
    strict_json,
};
use crate::model_pack::{
    digest::{CHUNK, hex},
    filesystem::{regular_reader, restricted_command, wait_success},
};
use anyhow::{Context, Result, ensure};
use reqwest::{
    blocking::{Body, Client},
    redirect::Policy,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::OpenOptions,
    io::{Read, Write},
    path::Path,
    process::Stdio,
    time::Duration,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Draft {
    pub id: u64,
    pub tag_name: String,
    pub draft: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AssetObject {
    pub id: u64,
    pub name: String,
    pub state: String,
    pub size: u64,
    pub digest: Option<String>,
}

pub struct DraftGuard<'a> {
    pub tag: &'a str,
    pub prior: Option<&'a Identities>,
    pub draft_id: Option<u64>,
}

pub fn check_draft(
    release: &Draft,
    assets: &[AssetObject],
    expected: &Pins,
    guard: &DraftGuard<'_>,
) -> Result<Identities> {
    ensure!(
        release.id > 0 && release.tag_name == guard.tag && release.draft,
        "Expected one matching unpublished draft"
    );
    if let Some(id) = guard.draft_id {
        ensure!(release.id == id, "Draft release identity changed");
    }
    ensure!(
        assets.len() == expected.len(),
        "Missing or extra draft assets"
    );
    let mut result = Identities::new();
    let mut ids = BTreeSet::new();
    for asset in assets {
        let pin = expected
            .get(&asset.name)
            .context("Missing, extra or duplicate draft asset name")?;
        ensure!(
            !result.contains_key(&asset.name),
            "Missing, extra or duplicate draft asset name"
        );
        validate_asset(asset, pin, &mut ids)?;
        result.insert(asset.name.clone(), AssetIdentity::new(asset.id, pin));
    }
    if let Some(prior) = guard.prior {
        ensure!(
            prior
                .iter()
                .all(|(name, pin)| result.get(name) == Some(pin)),
            "Previously verified draft asset changed"
        );
    }
    Ok(result)
}

fn validate_asset(asset: &AssetObject, pin: &AssetPin, ids: &mut BTreeSet<u64>) -> Result<()> {
    ensure!(
        asset.id > 0 && ids.insert(asset.id),
        "Invalid/duplicate draft asset ID"
    );
    ensure!(
        asset.state == "uploaded"
            && asset.size == pin.bytes
            && asset.digest.as_deref() == Some(&format!("sha256:{}", pin.sha256)),
        "Draft asset size/digest/state mismatch"
    );
    Ok(())
}

pub trait DraftApi {
    fn remote_tag(&mut self, commit: &str) -> Result<()>;
    fn get(&mut self) -> Result<(Draft, Vec<AssetObject>)>;
    fn download(&mut self, asset: &AssetIdentity, path: &Path) -> Result<()>;
    fn upload(&mut self, release_id: u64, path: &Path, pin: &AssetPin) -> Result<u64>;
    fn publish(&mut self, release_id: u64, prerelease: bool) -> Result<()>;
}

pub fn gh_repository() -> Result<String> {
    let repo = std::env::var("GITHUB_REPOSITORY")?;
    ensure!(valid_repository(&repo), "Invalid repository identity");
    Ok(repo)
}

fn valid_repository(repo: &str) -> bool {
    let parts: Vec<_> = repo.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && !matches!(*part, "." | "..")
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
        })
}

pub struct GithubDraft {
    repo: String,
    tag: String,
}

impl GithubDraft {
    pub fn new(repo: String, tag: String) -> Result<Self> {
        ensure!(
            valid_repository(&repo) && valid_tag(&tag),
            "Invalid repository or release tag"
        );
        Ok(Self { repo, tag })
    }
}

fn github_json<T: DeserializeOwned>(endpoint: &str) -> Result<Vec<T>> {
    let mut command = restricted_command("gh", true)?;
    command.args([
        "api",
        "--method",
        "GET",
        "-H",
        "X-GitHub-Api-Version: 2022-11-28",
        "--paginate",
        "--slurp",
        endpoint,
    ]);
    // Slurped release and asset pages may exceed a single response. Bound the
    // metadata generously while never buffering multi-GiB binary downloads.
    let raw = capture(
        command,
        Duration::from_secs(120),
        64 * MAX_METADATA_BYTES,
        "GitHub asset response",
    )?;
    let pages: Vec<Vec<T>> = strict_json(&raw)?;
    Ok(pages.into_iter().flatten().collect())
}

impl DraftApi for GithubDraft {
    fn remote_tag(&mut self, commit: &str) -> Result<()> {
        let tag = format!("refs/tags/{}", self.tag);
        let peeled = format!("{tag}^{{}}");
        let mut command = restricted_command("git", false)?;
        command.args(["ls-remote", "origin", &tag, &peeled]);
        let raw = capture(
            command,
            Duration::from_secs(60),
            MAX_METADATA_BYTES,
            "Release tag lookup",
        )?;
        let text = std::str::from_utf8(&raw)?;
        let mut refs = BTreeMap::new();
        for line in text.lines() {
            let row: Vec<_> = line.split_whitespace().collect();
            ensure!(
                row.len() == 2 && refs.insert(row[1], row[0]).is_none(),
                "Invalid remote tag response"
            );
        }
        ensure!(
            refs.get(peeled.as_str()).or_else(|| refs.get(tag.as_str())) == Some(&commit),
            "Release tag no longer identifies validated source"
        );
        Ok(())
    }

    fn get(&mut self) -> Result<(Draft, Vec<AssetObject>)> {
        let releases: Vec<Draft> =
            github_json(&format!("repos/{}/releases?per_page=100", self.repo))?;
        let mut matches = releases.into_iter().filter(|row| row.tag_name == self.tag);
        let release = matches
            .next()
            .context("Exact combined draft absent or already published")?;
        ensure!(
            matches.next().is_none() && release.draft && release.id > 0,
            "Exact combined draft absent or already published"
        );
        let assets = github_json(&format!(
            "repos/{}/releases/{}/assets?per_page=100",
            self.repo, release.id
        ))?;
        Ok((release, assets))
    }

    fn download(&mut self, asset: &AssetIdentity, path: &Path) -> Result<()> {
        ensure!(asset.id > 0, "Invalid asset download ID");
        let endpoint = format!("repos/{}/releases/assets/{}", self.repo, asset.id);
        let mut command = restricted_command("timeout", true)?;
        command.args([
            "--kill-after=5",
            "900",
            "gh",
            "api",
            "--method",
            "GET",
            "-H",
            "Accept: application/octet-stream",
            "-H",
            "X-GitHub-Api-Version: 2022-11-28",
            &endpoint,
        ]);
        let mut output = OpenOptions::new().create_new(true).write(true).open(path)?;
        let mut child = ChildGuard(
            command
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?,
        );
        let mut stdout = child
            .0
            .stdout
            .take()
            .context("Missing GitHub asset stream")?;
        stream_download(&mut stdout, &mut output, asset)?;
        wait_success(
            &mut child.0,
            Duration::from_secs(120),
            "GitHub asset download",
        )?;
        output.sync_all()?;
        Ok(())
    }

    fn upload(&mut self, release_id: u64, path: &Path, pin: &AssetPin) -> Result<u64> {
        upload_asset(&self.repo, release_id, path, pin)
    }

    fn publish(&mut self, release_id: u64, prerelease: bool) -> Result<()> {
        ensure!(release_id > 0, "Invalid draft ID");
        let mut command = restricted_command("gh", true)?;
        command.args([
            "api",
            "--method",
            "PATCH",
            "-H",
            "X-GitHub-Api-Version: 2022-11-28",
            &format!("repos/{}/releases/{release_id}", self.repo),
            "-F",
            "draft=false",
            "-F",
            &format!("prerelease={prerelease}"),
        ]);
        let raw = capture(
            command,
            Duration::from_secs(120),
            MAX_METADATA_BYTES,
            "Publication response",
        )?;
        let result: Draft = strict_json(&raw)?;
        ensure!(
            result.id == release_id && result.tag_name == self.tag && !result.draft,
            "Publication response did not confirm exact release"
        );
        Ok(())
    }
}

fn stream_download(
    source: &mut impl Read,
    output: &mut impl Write,
    pin: &AssetIdentity,
) -> Result<()> {
    let mut hash = Sha256::new();
    let mut total = 0;
    let mut buffer = vec![0; CHUNK];
    loop {
        let count = source.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(
            total <= pin.bytes,
            "Downloaded asset exceeded pinned length"
        );
        hash.update(&buffer[..count]);
        output.write_all(&buffer[..count])?;
    }
    ensure!(
        total == pin.bytes && hex(hash.finalize().as_slice()) == pin.sha256,
        "Downloaded asset integrity mismatch"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Uploaded {
    id: u64,
    name: String,
    size: u64,
    digest: Option<String>,
}

fn upload_asset(repo: &str, release_id: u64, path: &Path, pin: &AssetPin) -> Result<u64> {
    ensure!(
        release_id > 0 && valid_repository(repo),
        "Invalid draft upload identity"
    );
    let mut source = regular_reader(path)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("Invalid upload filename")?;
    ensure!(
        pin_open_file(name, &mut source)? == *pin,
        "Upload file changed before transmission"
    );
    let mut response = request_upload(repo, release_id, source, pin)?;
    let mut raw = Vec::new();
    response
        .by_ref()
        .take(MAX_METADATA_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    ensure!(
        response.status().as_u16() == 201 && raw.len() <= MAX_METADATA_BYTES,
        "Draft upload failed; remains unpublished"
    );
    let result: Uploaded = strict_json(&raw)?;
    ensure!(
        result.id > 0
            && result.name == pin.name
            && result.size == pin.bytes
            && result.digest.as_deref() == Some(&format!("sha256:{}", pin.sha256)),
        "Uploaded asset identity mismatch"
    );
    Ok(result.id)
}

fn request_upload(
    repo: &str,
    release_id: u64,
    source: std::fs::File,
    pin: &AssetPin,
) -> Result<reqwest::blocking::Response> {
    let mut url = reqwest::Url::parse(&format!(
        "https://uploads.github.com/repos/{repo}/releases/{release_id}/assets"
    ))?;
    url.query_pairs_mut().append_pair("name", &pin.name);
    // Never redirect a draft upload or expose its token to another endpoint.
    let client = Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(120))
        .build()?;
    Ok(client
        .post(url)
        .bearer_auth(std::env::var("GH_TOKEN")?)
        .header("Content-Type", "application/octet-stream")
        .header("Content-Length", pin.bytes)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .header("User-Agent", "gigastt-release")
        .body(Body::sized(source, pin.bytes))
        .send()?)
}
