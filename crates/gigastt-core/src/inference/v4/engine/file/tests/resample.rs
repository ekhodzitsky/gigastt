use super::*;

#[test]
fn test_v4_file_post_resample_limit_and_cancel() {
    assert_eq!(
        finish_decoded(vec![0.0; 480_000], 30.0, None)
            .unwrap()
            .len(),
        480_000
    );
    assert!(matches!(
        finish_decoded(vec![0.0; 480_001], 30.0, None),
        Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 30.0
    ));
    assert!(matches!(
        finish_decoded(vec![0.0; 319], 30.0, None),
        Err(GigasttError::InvalidAudio { .. })
    ));
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        Input::Bytes(Bytes::from_static(b"invalid")).full(None, Some(&cancelled)),
        Err(GigasttError::Cancelled)
    ));
    assert!(matches!(
        Input::Path(Path::new("/not/a/real/audio/file")).full(None, Some(&cancelled)),
        Err(GigasttError::Cancelled)
    ));
    assert!(matches!(
        finish_decoded(vec![0.0; 320], 30.0, Some(&cancelled)),
        Err(GigasttError::Cancelled)
    ));
}
