use super::*;

#[test]
fn test_changed_in_flight_file_must_settle_again_before_retry() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.wav");
    std::fs::write(&path, "first").unwrap();
    let mut watcher = Watcher::default();
    let mut entry = WatchEntry {
        sig: FileSignature::read(&path).unwrap(),
        status: WatchStatus::InFlight,
    };
    std::fs::write(&path, "new version").unwrap();
    let sig = FileSignature::read(&path).unwrap();
    assert!(!entry.observe(sig, 1));
    assert!(!entry.observe(sig, 1));
    assert!(entry.status.running());
    watcher.known.insert(path.clone(), entry);
    watcher.complete((path.clone(), Err(anyhow::anyhow!("superseded"))));
    assert_eq!(watcher.summary, WatchSummary::default());

    let entry = watcher.known.get_mut(&path).unwrap();
    assert!(!entry.observe(sig, 2));
    assert!(entry.observe(sig, 2));
}
