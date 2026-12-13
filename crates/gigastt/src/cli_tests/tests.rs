//! Model-free coverage of the help presented by the binary.
use super::command;
use clap::error::ErrorKind;

fn help(args: &[&str]) -> String {
    let result = command().try_get_matches_from(["gigastt"].iter().chain(args));
    let error = result.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::DisplayHelp);
    error.to_string()
}

#[test]
fn test_short_help_suggests_working_examples() {
    let text = help(&["-h"]);
    assert!(text.contains("gigastt transcribe recording.wav"));
    assert!(text.contains("gigastt serve"));
    assert!(!text.contains("--model-family"));
    assert!(help(&["--help"]).contains("--model-family"));
}

#[test]
fn test_short_help_keeps_common_options_and_links_to_full_help() {
    for (name, common, advanced) in [
        ("serve", "--port", "--pool-size"),
        ("transcribe", "--output", "--vad-threshold"),
        ("transcribe-batch", "--format", "--retries"),
        ("watch", "--format", "--settle-polls"),
        ("download", "--model-dir", "--pack"),
    ] {
        let short = help(&[name, "-h"]);
        assert!(short.contains(common), "{short}");
        assert!(short.contains("--help"), "{short}");
        assert!(!short.contains(advanced), "{short}");
        let full = help(&[name, "--help"]);
        assert!(help(&["help", name]).contains(advanced));
        assert!(full.contains(common) && full.contains(advanced), "{full}");
    }
}

#[test]
fn test_short_help_does_not_change_advanced_argument_parsing() {
    let parsed = command()
        .try_get_matches_from(["gigastt", "serve", "--pool-size", "3"])
        .unwrap();
    let serve = parsed.subcommand_matches("serve").unwrap();
    assert_eq!(serve.get_one::<usize>("pool_size"), Some(&3));
}
