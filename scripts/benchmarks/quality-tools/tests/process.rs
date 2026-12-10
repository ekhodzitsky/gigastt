use gigastt_quality_tools::measure::logged;
use std::{fs, process::Command, thread, time::Duration};

#[test]
fn test_timeout_kills_the_process_group() {
    let temp = tempfile::tempdir().unwrap();
    let marker = temp.path().join("marker");
    let log = temp.path().join("log");
    let mut command = Command::new("sh");
    command
        .args(["-c", "sleep 3; touch \"$1\"", "sh"])
        .arg(&marker);
    let error = logged(&mut command, &log, 1).unwrap_err();
    assert!(error.to_string().contains("timed out"));
    thread::sleep(Duration::from_secs(3));
    assert!(!marker.exists(), "measurement subprocess leaked");
}

#[test]
fn test_failure_is_not_silently_accepted() {
    let temp = tempfile::tempdir().unwrap();
    let log = temp.path().join("log");
    let error = logged(
        Command::new("sh").args(["-c", "echo failed >&2; exit 7"]),
        &log,
        10,
    )
    .unwrap_err();
    assert!(error.to_string().contains("exit status: 7"));
    assert!(fs::read_to_string(log).unwrap().contains("failed"));
}
