use super::*;

#[test]
fn test_http_and_embedded_credentials_rejected() {
    assert!(require_https("http://example.invalid/model").is_err());
    assert!(require_https("https://user@example.invalid/model").is_err());
    assert!(require_https("https://example.invalid/model").is_ok());
}

#[test]
fn test_https_redirect_cannot_downgrade_to_http() {
    // The redirect handler uses this exact predicate before following a URL.
    let insecure = Url::parse("http://example.invalid/model").unwrap();
    let https = Url::parse("https://example.invalid/model").unwrap();
    assert!(!allowed_target(&insecure));
    assert!(allowed_target(&https));
}

#[test]
fn test_http_never_creates_download_file() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("download.tar.gz");
    assert!(download_archive("http://example.invalid/model", &output).is_err());
    assert!(!output.exists());
}
