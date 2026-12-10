//! HTTPS-only bounded downloader; all redirects obey the same URL policy.
use crate::{MAX_ARCHIVE_BYTES, digest::CHUNK, filesystem::create_output};
use anyhow::{Result, ensure};
use reqwest::{Url, blocking::Client, redirect::Policy};
use std::{
    io::{Read, Write},
    path::Path,
    time::Duration,
};

pub fn require_https(value: &str) -> Result<Url> {
    let authority = value
        .split_once("://")
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("https"))
        .and_then(|(_, rest)| rest.split(['/', '?', '#']).next());
    ensure!(
        authority.is_some_and(|host| !host.is_empty() && !host.contains('@')),
        "Only explicit HTTPS URLs without embedded credentials are accepted"
    );
    let url = Url::parse(value)?;
    ensure!(
        allowed_target(&url),
        "Only explicit HTTPS URLs without embedded credentials are accepted"
    );
    Ok(url)
}

fn allowed_target(url: &Url) -> bool {
    url.scheme() == "https"
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none()
}

fn client() -> Result<Client> {
    let policy = Policy::custom(|attempt| {
        if allowed_target(attempt.url()) && attempt.previous().len() < 10 {
            attempt.follow()
        } else {
            attempt.error("Redirect must use HTTPS without embedded credentials")
        }
    });
    Ok(Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(60))
        .redirect(policy)
        .build()?)
}

pub fn download_archive(url: &str, output: &Path) -> Result<()> {
    let url = require_https(url)?;
    let mut response = client()?.get(url).send()?.error_for_status()?;
    ensure!(
        response
            .content_length()
            .is_none_or(|size| size <= MAX_ARCHIVE_BYTES),
        "Download exceeds archive size limit"
    );
    let mut file = create_output(output)?;
    let mut buffer = vec![0; CHUNK];
    let mut total = 0;
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(
            total <= MAX_ARCHIVE_BYTES,
            "Download exceeds archive size limit"
        );
        file.write_all(&buffer[..count])?;
    }
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
