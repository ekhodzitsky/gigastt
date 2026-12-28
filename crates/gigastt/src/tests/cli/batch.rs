use super::*;

isolated_env_test!(test_cli_transcribe_batch_defaults,
    [("GIGASTT_FORMAT", None), ("GIGASTT_BATCH_RETRIES", None)] => {
        let cli = Cli::parse_from(["gigastt", "transcribe-batch", "samples/", "out/"]);
        match cli.command {
            Commands::TranscribeBatch(TranscribeBatchArgs {
                input_dir,
                output_dir,
                engine,
                output,
            }) => {
                assert_eq!(input_dir, "samples/");
                assert_eq!(output_dir, "out/");
                assert_eq!(engine.pool_size, 2);
                assert_eq!(engine.model.model_variant, None);
                assert_eq!(output.format, "txt,json");
                assert_eq!(output.move_to, None);
                assert!(!output.delete_source);
                assert_eq!(output.retries, None);
            }
            _ => panic!("expected TranscribeBatch"),
        }
    },
);

#[test]
fn test_cli_transcribe_batch_flags() {
    let cli = Cli::parse_from([
        "gigastt",
        "transcribe-batch",
        "in/",
        "out/",
        "--format",
        "md,srt",
        "--move-to",
        "in/done",
        "--pool-size",
        "4",
        "--retries",
        "1",
    ]);
    match cli.command {
        Commands::TranscribeBatch(TranscribeBatchArgs { engine, output, .. }) => {
            assert_eq!(engine.pool_size, 4);
            assert_eq!(output.format, "md,srt");
            assert_eq!(output.move_to, Some("in/done".to_string()));
            assert_eq!(output.retries, Some(1));
        }
        _ => panic!("expected TranscribeBatch"),
    }
}

#[test]
fn test_cli_transcribe_batch_move_to_conflicts_with_delete_source() {
    let res = Cli::try_parse_from([
        "gigastt",
        "transcribe-batch",
        "in/",
        "out/",
        "--move-to",
        "done/",
        "--delete-source",
    ]);
    assert!(res.is_err(), "--move-to and --delete-source must conflict");
}

isolated_env_test!(test_cli_watch_defaults,
    [("GIGASTT_WATCH_POLL_INTERVAL_MS", None), ("GIGASTT_WATCH_SETTLE_POLLS", None), ("GIGASTT_FORMAT", None)] => {
        let cli = Cli::parse_from(["gigastt", "watch", "in/", "out/"]);
        match cli.command {
            Commands::Watch(WatchArgs {
                input_dir,
                output_dir,
                poll_interval_ms,
                settle_polls,
                engine,
                output,
            }) => {
                assert_eq!(input_dir, "in/");
                assert_eq!(output_dir, "out/");
                assert_eq!(poll_interval_ms, 1000);
                assert_eq!(settle_polls, 2);
                assert_eq!(engine.pool_size, 2);
                assert_eq!(output.format, "txt,json");
            }
            _ => panic!("expected Watch"),
        }
    },
);

#[test]
fn test_cli_watch_flags() {
    let cli = Cli::parse_from([
        "gigastt",
        "watch",
        "in/",
        "out/",
        "--poll-interval-ms",
        "250",
        "--settle-polls",
        "4",
        "--delete-source",
    ]);
    match cli.command {
        Commands::Watch(WatchArgs {
            poll_interval_ms,
            settle_polls,
            output,
            ..
        }) => {
            assert_eq!(poll_interval_ms, 250);
            assert_eq!(settle_polls, 4);
            assert!(output.delete_source);
        }
        _ => panic!("expected Watch"),
    }
}
