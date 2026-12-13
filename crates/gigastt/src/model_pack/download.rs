//! Explicit HTTPS-only retrieval with bounded byte counts and deadlines.

use anyhow::{Result, ensure};
use reqwest::{Url, blocking::Client, redirect::Policy};
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::Path,
    time::{Duration, Instant},
};

use crate::model_pack::digest::CHUNK;

const DEADLINE: Duration = Duration::from_secs(900);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

pub fn require_https(value: &str) -> Result<Url> {
    let authority = value
        .split_once("://")
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("https"))
        .and_then(|(_, rest)| rest.split(['/', '?', '#']).next());
    ensure!(
        authority.is_some_and(|part| !part.is_empty() && !part.contains('@'))
            && !value.contains('#')
            && !value.contains('\\'),
        "Only explicit HTTPS URLs without user info or fragment are accepted"
    );
    let url = Url::parse(value)?;
    ensure!(
        valid_url(&url),
        "Only explicit HTTPS URLs without user info or fragment are accepted"
    );
    Ok(url)
}

fn valid_url(url: &Url) -> bool {
    url.scheme() == "https"
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
}

fn client() -> Result<Client> {
    let policy = Policy::custom(|attempt| {
        if valid_url(attempt.url()) && attempt.previous().len() < 10 {
            attempt.follow()
        } else {
            attempt.error("Redirect must use explicit HTTPS without user info or fragment")
        }
    });
    Ok(Client::builder()
        .https_only(true)
        .timeout(REQUEST_TIMEOUT)
        .connect_timeout(REQUEST_TIMEOUT)
        .redirect(policy)
        .build()?)
}

pub fn download_bounded(url: &Url, output: &Path, cap: u64) -> Result<()> {
    ensure!(valid_url(url), "Only explicit HTTPS URLs are accepted");
    let deadline = Instant::now() + DEADLINE;
    let mut response = client()?.get(url.clone()).send()?.error_for_status()?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    let mut total = 0;
    let mut buffer = vec![0; CHUNK];
    loop {
        ensure!(Instant::now() <= deadline, "Download deadline exceeded");
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        ensure!(total <= cap, "Download exceeds pinned size limit");
        ensure!(Instant::now() <= deadline, "Download deadline exceeded");
        file.write_all(&buffer[..count])?;
    }
    file.sync_all()?;
    Ok(())
}

pub fn offline_requested(explicit: bool) -> bool {
    explicit
        || std::env::var("GIGASTT_OFFLINE").is_ok_and(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}
