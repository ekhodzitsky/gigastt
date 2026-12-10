use anyhow::Result;
use gigastt_quality_tools::{
    digest,
    prepare::{self, Attempt, Fetch, Manifest, open_with_retry},
    wav::{self, Layout},
};
use serde_json::json;
use std::{
    fs,
    io::{Cursor, Read},
    time::Duration,
};

struct Mock {
    wav: Vec<u8>,
    metadata: Vec<u8>,
    urls: Vec<String>,
}

impl Fetch for Mock {
    fn get(&mut self, url: &str) -> Result<Box<dyn Read>> {
        self.urls.push(url.to_owned());
        Ok(Box::new(Cursor::new(if url == "audio-url" {
            self.wav.clone()
        } else {
            self.metadata.clone()
        })))
    }
}

#[test]
fn test_metadata_batched_and_verified_audio_reused() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = root.join("source.wav");
    wav::write(&source, &[1, 0].repeat(160), Layout::default()).unwrap();
    let joined = root.join("joined.wav");
    wav::write(&joined, &[1, 0].repeat(320), Layout::default()).unwrap();
    assert_eq!(
        digest(&joined).unwrap(),
        "d66d8054cee95c2921c1fa8345a185998fb04df767b954e436edb44f10897531"
    );
    let parts: Vec<_> = (4..=5)
        .map(
            |i| json!({"row":i,"reference":format!("words {i}"),"sha256":digest(&source).unwrap()}),
        )
        .collect();
    let manifest:Manifest=serde_json::from_value(json!({"samples":[{"id":"sample","file":"sample.wav","sha256":digest(&joined).unwrap(),"parts":parts}]})).unwrap();
    let rows:Vec<_>=(4..=5).map(|i|json!({"row_idx":i,"row":{"text":format!("words {i}"),"audio":[{"src":"audio-url"}]}})).collect();
    let mut fetcher = Mock {
        wav: fs::read(source).unwrap(),
        metadata: serde_json::to_vec(&json!({"rows":rows})).unwrap(),
        urls: Vec::new(),
    };
    let audio = root.join("corpus");
    prepare::prepare(&audio, &manifest, &mut fetcher).unwrap();
    assert_eq!(
        fetcher
            .urls
            .iter()
            .filter(|url| url.contains("datasets-server"))
            .count(),
        1
    );
    assert!(fetcher.urls[0].contains("&offset=4&length=2"));
    fetcher.urls.clear();
    prepare::prepare(&audio, &manifest, &mut fetcher).unwrap();
    assert!(fetcher.urls.is_empty());
    fs::write(audio.join("sample.wav"), b"corrupt").unwrap();
    assert!(prepare::prepare(&audio, &manifest, &mut fetcher).is_err());
}

fn attempt(status: u16, delay: Option<&str>, body: &[u8]) -> Attempt {
    Attempt {
        status,
        retry_after: delay.map(str::to_owned),
        body: Box::new(Cursor::new(body.to_vec())),
    }
}

#[test]
fn test_retry_after_delay_respected() {
    let mut responses = [attempt(429, Some("2"), b""), attempt(200, None, b"ok")].into_iter();
    let mut sleep = Vec::new();
    let mut body =
        open_with_retry(|| Ok(responses.next().unwrap()), |delay| sleep.push(delay)).unwrap();
    let mut text = String::new();
    body.read_to_string(&mut text).unwrap();
    assert_eq!(text, "ok");
    assert_eq!(sleep, [Duration::from_secs(2)]);
}

#[test]
fn test_non_transient_failure_not_retried() {
    let mut calls = 0;
    assert!(
        open_with_retry(
            || {
                calls += 1;
                Ok(attempt(404, None, b""))
            },
            |_| panic!("no retry")
        )
        .is_err()
    );
    assert_eq!(calls, 1);
}

#[test]
fn test_long_retry_after_fails_without_early_retry() {
    assert!(
        open_with_retry(
            || Ok(attempt(429, Some("301"), b"")),
            |_| panic!("early retry")
        )
        .is_err()
    );
}
