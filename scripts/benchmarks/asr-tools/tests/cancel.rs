//! Keep process-wide signal state in its own test binary.
#![cfg(unix)]

use gigastt_asr_tools::commands;
use std::{process::Command, time::Duration};

#[test]
fn test_cancelled_build_reaps_child_and_blocks_measurements() {
    gigastt_revision_tools::install_cancellation().unwrap();
    let mut child = Command::new("sh");
    child.args(["-c", "kill -TERM \"$PPID\"; exec sleep 15"]);
    let failure = commands::capture(&mut child, Duration::from_secs(5)).unwrap_err();
    assert!(failure.to_string().contains("cancelled"));
    assert!(gigastt_revision_tools::pair::parallel(|_| Ok(())).is_err());
}
