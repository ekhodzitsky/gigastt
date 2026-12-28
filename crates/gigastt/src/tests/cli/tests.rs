//! Model-free coverage of the help presented by the binary.
use crate::dispatch::command;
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

fn stable_prefix(args: &[&str]) -> bool {
    let matches = command()
        .try_get_matches_from(["gigastt", "serve"].iter().chain(args))
        .unwrap();
    matches
        .subcommand_matches("serve")
        .unwrap()
        .get_flag("stream_stable_prefix")
}

super::isolated_env_test!(test_stream_stable_prefix_respects_explicit_values,
    [("GIGASTT_STREAM_STABLE_PREFIX", None)] => {
        assert!(stable_prefix(&[]));
        assert!(stable_prefix(&["--stream-stable-prefix"]));
        assert!(stable_prefix(&["--stream-stable-prefix=true"]));
        assert!(!stable_prefix(&["--stream-stable-prefix=false"]));
        let invalid = ["gigastt", "serve", "--stream-stable-prefix=invalid"];
        assert!(command().try_get_matches_from(invalid).is_err());
    },
    [("GIGASTT_STREAM_STABLE_PREFIX", Some("false"))] => {
        assert!(!stable_prefix(&[]));
        assert!(stable_prefix(&["--stream-stable-prefix"]));
        assert!(stable_prefix(&["--stream-stable-prefix=true"]));
    },
    [("GIGASTT_STREAM_STABLE_PREFIX", Some("true"))] => {
        assert!(!stable_prefix(&["--stream-stable-prefix=false"]));
    },
);

#[cfg(feature = "quantize")]
#[test]
fn test_quantize_help_hides_legacy_flag_and_limits_experimental_option_to_long_help() {
    let short = help(&["quantize", "-h"]);
    assert!(short.contains("--force"));
    assert!(!short.contains("--skip-conv"));
    assert!(!short.contains("--quantize-conv"));
    for full in [help(&["quantize", "--help"]), help(&["help", "quantize"])] {
        assert!(!full.contains("--skip-conv"), "{full}");
        assert!(full.contains("--quantize-conv"), "{full}");
    }
}

#[test]
fn test_serve_full_help_groups_advanced_settings() {
    let short = help(&["serve", "-h"]);
    let full = help(&["serve", "--help"]);
    for (heading, flag) in [
        ("Background jobs:", "--jobs-ttl-secs"),
        ("Voice activity detection:", "--vad-threshold"),
        ("Streaming:", "--stream-stable-prefix"),
        ("Metrics:", "--metrics-listen"),
        ("Vocabulary:", "--hotwords-file"),
    ] {
        assert!(!short.contains(heading));
        let section = full.split_once(heading).unwrap().1;
        assert!(
            section
                .lines()
                .take_while(|line| line.is_empty() || line.starts_with(' '))
                .any(|line| line.contains(flag))
        );
    }
}

#[test]
fn test_transcription_help_examples_parse() {
    for name in ["transcribe", "transcribe-batch", "watch"] {
        let short = help(&[name, "-h"]);
        let example = short
            .lines()
            .find(|line| line.trim_start().starts_with("gigastt "))
            .unwrap();
        let parsed = command()
            .try_get_matches_from(example.split_whitespace())
            .unwrap();
        assert_eq!(parsed.subcommand_name(), Some(name));
    }
}
