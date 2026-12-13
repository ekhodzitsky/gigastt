//! CLI parse tests for `gigastt` subcommands. Homed next to `main.rs`.

pub(super) use super::serve::ServeProfile;
pub(super) use super::*;
pub(super) use gigastt::server;

pub(super) use crate::test_env::isolated_env_test;

mod batch;
mod download;
mod parse;
mod serve;
mod tests;
mod transcribe;

#[test]
fn test_v4_parse_isolated_from_inherited_encoder_threads() {
    const KEY: &str = "GIGASTT_ENCODER_INTRA_THREADS";
    let before = std::env::var_os(KEY);
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "v4_cli::tests::test_multilingual_file_profile_admits_explicit_streaming_selection_but_not_v4_pack",
            "--nocapture",
        ])
        .env(KEY, "6")
        .output()
        .unwrap();
    assert_eq!(std::env::var_os(KEY), before);
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("running 1 test"),
        "v4 parser control failed in the inherited test environment:\n{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
}
